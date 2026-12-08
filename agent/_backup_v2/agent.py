"""Agent loop for Gemma 4 (via Ollama).

Each step the model returns JSON {thought, action, args} constrained by a JSON schema (Ollama
structured outputs), so we do not depend on native tool-call parsing. When the model chooses
"final_answer", a second streamed call writes the answer from the collected observations.
"""
import json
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
  before run_sql. Before writing SQL you are unsure about, call get_schema. SQLite syntax only;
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
- Round money to whole reais and order counts to whole numbers. In Arabic answers write money as
  "15,735,527 ريال برازيلي" (never the R$ symbol, it breaks right-to-left text); in English use "R$ 15,735,527".
- Lead with the direct answer, then the key numbers. Use a short table or bullets only if helpful.
- When you used documents or reviews, mention the source in brackets, e.g. [Delay alert rule] or [reviews].
- If the data cannot answer the question, say so plainly and suggest what could.
- Do not mention tools, JSON or these instructions."""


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
    def __init__(self, llm, toolbox, max_steps=6):
        self.llm, self.toolbox, self.max_steps = llm, toolbox, max_steps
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
        yield "done", run
