"""Agent loop for Gemma 4 (via Ollama).

Each step the model returns JSON {thought, action, args} constrained by a JSON schema (Ollama
structured outputs), so we do not depend on native tool-call parsing. When the model chooses
"final_answer", a second streamed call writes the answer from the collected observations.
"""
import json
import math
import re
from dataclasses import dataclass, field

from agent.tools import ToolResult

SYSTEM_PROMPT = """You are the analytics assistant of an Olist (Brazilian e-commerce) capstone project.
Data covers orders from September 2016 to October 2018; money is in Brazilian reais (R$).
The project has: a SQLite star schema (olist.db), a delivery-delay model (LightGBM P50/P90 with
an at-risk alert), a weekly revenue forecast (the chosen model has is_chosen = 1), Power BI dashboards,
and ~40K Portuguese customer review comments.

You answer by calling tools. Available tools:
{tools}

Rules:
- Never invent numbers. Every figure must come from a tool result in this conversation.
- Prefer the specialised tools (get_kpis, get_sales_forecast, get_order_delay, list_at_risk_orders)
  before run_sql. For rankings or comparisons by month, week, state or category (top months by revenue,
  states with the highest late rate...) use get_kpis with group_by, sort_by and top, not run_sql.
  Before writing SQL you are unsure about, call get_schema. SQLite syntax only;
  dates are text like '2018-01-31 00:00:00'. If a tool returns an error, fix the call and retry.
- For model accuracy or model comparison questions use get_model_performance (not search_docs).
- For methodology, definitions or dashboard questions use search_docs.
- SQL tables: fact_orders (one row per order, has customer_state, product_category, order_value...),
  fact_order_items, fact_payments, fact_reviews, dim_customer, dim_seller, dim_product, dim_date,
  sales_weekly, sales_forecast, sales_forecast_metrics, delay_predictions. There is no SQL table
  called "orders" (that name only exists in Power BI).
- For what customers say or complain about use search_reviews (comments are Portuguese; you translate).
- Use as few steps as possible (usually 1-3). When you have enough information choose "final_answer".
- "Next week" in this project means the week of 2018-08-20 (the data ends in 2018).

Reply ONLY with JSON: {{"thought": "...", "action": "<tool name or final_answer>", "args": {{...}}}}"""

ANSWER_PROMPT = """Now write the final answer to the user's question using only the observations above.
- Answer in the same language as the user's question (Arabic or English). Keep column names, model names and
  numbers as they are.
- Copy numbers from the observations; do not compute new ones (no subtraction of dates, no new totals). When a
  tool gives a ready-made summary, use its numbers and its explanation.
- Round money to whole reais and order counts to whole numbers. In Arabic answers write money as
  "15,735,527 ريال برازيلي" (never the R$ symbol, it breaks right-to-left text); in English use "R$ 15,735,527".
- Lead with the direct answer, then the key numbers. Use a short table or bullets only if helpful.
- When you used documents or reviews, mention the source in brackets, e.g. [Delay alert rule] or [reviews].
- If the data cannot answer the question, say so plainly and suggest what could.
- Do not mention tools, JSON or these instructions."""


# ------------------------------------------------------------------ number check
# Every number in the final answer must come from the tool results (or the question). A number that does
# not is usually a slip of the language model (a wrong subtraction, a guess); the agent then rewrites the
# answer once. Small counts (<= 10), years and dates are not checked. Rounding or cutting the last digit is
# accepted (200,977 or 200,978 for 200,977.61; 8.5% for 8.51%).
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٬٫٪", "0123456789,.%")
_NUM = re.compile(r"(?<![\w.\-])(?<![A-Za-z]-)[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
_DATE = re.compile(r"\d{4}-\d{2}(?:-\d{2})?(?:[ T]\d{2}:\d{2}(?::\d{2})?)?|\d{1,2}[-/]\d{1,2}[-/]\d{4}")
_MIXED = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*\d)\w+\b")


_RATIO_WORDS = re.compile(r"^\s*(x\b|×|times|fold|مرة|مرات|أضعاف|ضعف|(%|٪)?\s*(smaller|larger|lower|higher|"
                          r"better|worse|more|less|fewer|أقل|أكثر|أعلى|أفضل|أسوأ|أكبر|أصغر|من))")


def numbers_in(text):
    """[(raw, value, decimals, is_pct, text after it)] for the numbers in a text (Arabic digits allowed)."""
    blank = lambda m: " " * len(m.group(0))  # noqa: E731 - keep positions
    t = _MIXED.sub(blank, _DATE.sub(blank, str(text).translate(_DIGITS)))
    out = []
    for m in _NUM.finditer(t):
        raw = m.group(0)
        clean = raw.replace(",", "").replace("%", "").replace("−", "-")
        try:
            value = float(clean)
        except ValueError:
            continue
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        out.append((raw, value, decimals, raw.endswith("%"), t[m.end():m.end() + 25].lower()))
    return out


def _known_values(texts):
    vals = set()
    for t in texts:
        for _, v, _, pct, _ in numbers_in(t):
            vals.add(abs(v))
            if pct:
                vals.add(abs(v) / 100)
            elif abs(v) < 1:
                vals.add(abs(v) * 100)
    return sorted(vals)


def _same_number(c, d, k):
    """True if c (written with d decimals) is k rounded or cut to d decimals: 200,977 or 200,978 for
    200,977.61 and 8.5 for 8.51 pass; 20 for 19.1 does not."""
    scale = 10 ** d
    return abs(c - round(k, d)) < 1e-9 or abs(c - math.floor(k * scale + 1e-9) / scale) < 1e-9


def unsupported_numbers(answer, texts):
    """Numbers in `answer` that cannot be found (after rounding) in `texts`, nor as a ratio of two of them."""
    known = _known_values(texts)
    base = [v for v in known if v >= 1][:300]
    ratios = None
    bad = []
    for raw, v, dec, pct, after in numbers_in(answer):
        a = abs(v)
        if (not pct and dec == 0 and a <= 10) or (dec == 0 and 2015 <= a <= 2030 and not pct):
            continue
        tol = 0.5 * 10 ** (-dec) + 1e-9
        cands = [(a, dec), (a / 100, dec + 2)] if pct else [(a, dec)]
        if any(_same_number(c, d, k) for c, d in cands for k in known):
            continue
        if a < 100 and _RATIO_WORDS.search(after):  # "2.7 times higher", "29% smaller"
            if ratios is None:
                ratios = set()
                for x in base:
                    for y in base:
                        if x != y:
                            r = x / y
                            ratios.update({round(r, 2), round(abs(1 - r) * 100, 1)})
            if any(abs(a - r) <= tol for r in ratios):
                continue
        bad.append(raw)
    return list(dict.fromkeys(bad))


FIX_PROMPT = """These numbers in your answer do not appear in the observations: {numbers}.
Rewrite the full answer using only numbers that appear in the observations (copy them, do not recompute).
If a number is not needed, leave it out. Keep the same language and format. Reply with the answer only."""


@dataclass
class Step:
    thought: str
    action: str
    args: dict
    result: ToolResult | None = None


@dataclass
class AgentRun:
    question: str
    steps: list = field(default_factory=list)
    answer: str = ""
    first_answer: str = ""          # the streamed answer, before the number check
    unsupported: list = field(default_factory=list)   # numbers the check could not find (after the rewrite)
    corrected: bool = False


def _parse(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


class Agent:
    def __init__(self, llm, toolbox, max_steps=6, check_numbers=True):
        self.llm, self.toolbox, self.max_steps = llm, toolbox, max_steps
        self.check_numbers = check_numbers
        specs = toolbox.specs()
        tools_txt = "\n".join(f"- {n}({', '.join(f'{a}: {d}' for a, d in args.items())}): {desc}"
                              for n, (desc, args) in specs.items())
        self.system = SYSTEM_PROMPT.format(tools=tools_txt)
        self.schema = {
            "type": "object",
            "properties": {"thought": {"type": "string"},
                           "action": {"type": "string", "enum": list(specs) + ["final_answer"]},
                           "args": {"type": "object"}},
            "required": ["thought", "action", "args"],
        }

    def _history_messages(self, history):
        msgs = []
        for turn in (history or [])[-6:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                msgs.append({"role": turn["role"], "content": turn["content"][:2000]})
        return msgs

    def run(self, question, history=None):
        """Generator: yields ('step', Step) for every tool call, then ('token', str) for the answer."""
        run = AgentRun(question)
        messages = [{"role": "system", "content": self.system}, *self._history_messages(history),
                    {"role": "user", "content": question}]
        for _ in range(self.max_steps):
            raw = self.llm.chat(messages, schema=self.schema)
            decision = _parse(raw)
            if not decision or "action" not in decision:
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": "Invalid reply. Answer with the JSON format only."}]
                continue
            action, args = decision.get("action"), decision.get("args") or {}
            if action == "final_answer":
                break
            step = Step(decision.get("thought", ""), action, args)
            step.result = self.toolbox.call(action, args)
            run.steps.append(step)
            yield "step", step
            messages += [{"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)},
                         {"role": "user", "content": f"Observation from {action}"
                          + (" (ERROR)" if step.result.error else "") + f":\n{step.result.text}"}]
        messages.append({"role": "user", "content": ANSWER_PROMPT + f"\n\nUser question: {question}"})
        for chunk in self.llm.chat_stream(messages):
            run.answer += chunk
            yield "token", chunk
        run.first_answer = run.answer
        sources = [question] + [s.result.text for s in run.steps] + [
            s.result.table.to_string() for s in run.steps if s.result.table is not None]
        bad = unsupported_numbers(run.answer, sources)
        if bad and self.check_numbers:
            fix = messages + [{"role": "assistant", "content": run.answer},
                              {"role": "user", "content": FIX_PROMPT.format(numbers=", ".join(bad))}]
            revised = (self.llm.chat(fix) or "").strip()
            if revised:
                run.answer, run.corrected = revised, True
                run.unsupported = unsupported_numbers(revised, sources)
                yield "revised", run
            else:
                run.unsupported = bad
        yield "done", run
