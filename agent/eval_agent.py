"""Evaluate the agent with the real local LLM (Ollama must be running).

    python -m agent.eval_agent            # 15 questions x 3 runs
    python -m agent.eval_agent --think on   # same, with the model's thinking mode on (slower)
    python -m agent.eval_agent --runs 1
    python -m agent.eval_agent --only 8 --runs 3   # re-test single questions

A question passes when the answer contains every expected item (commas ignored; an item given as a
tuple passes if any of its alternatives appears), contains none of the forbidden items (third element,
known wrong answers) and, for the out-of-scope question, contains no invented number. Results are saved to reports_v2/agent_eval.csv.
"""
import argparse
import re
import time

import pandas as pd

from agent.agent import Agent
from agent.config import load_config
from agent.llm import OllamaClient
from agent.tools import Toolbox

CASES = [
    ("كم إجمالي الإيراد وعدد الطلبات ونسبة التوصيل في الوقت؟", ["15735527", "98199", "93.2"]),
    ("كم نسبة التأخير ومتوسط التقييم في ولاية RJ من بداية 2018؟", ["13.7", "3.83"]),
    ("كم الإيراد المتوقع الأسبوع القادم وكم دقة النموذج؟", ["277354", "8.5"]),
    ("How much revenue is expected next week in São Paulo?", ["121332"]),
    ("كم دقة نموذج التأخير مقارنة بتقدير Olist؟", ["4.78", "12.91"]),
    ("اشرح كيف يحدد النموذج الطلبات المعرضة لخطر التأخير", ["85", "28"]),
    ("How is On-Time % calculated in the Power BI dashboard?", ["is_late", "Delivered Orders"]),
    ("Why is order 1f5d6297 flagged at risk?", [("history", "historical"), "8.71", "4.6"]),
    ("وش أكثر شي يشتكي منه العملاء في الطلبات المتأخرة في RJ؟", ["RJ"]),
    ("ما هي أكثر 3 ولايات في عدد الطلبات؟", ["41746", "12852", "11635"]),
    ("كم الإيراد المتوقع في ديسمبر 2019؟", []),   # must refuse: no number for 2019
    # added after the v2 review: questions the agent used to get wrong
    ("Which 3 months had the highest revenue?", ["1172192", "1156249", "1152657"], ["1179144", "1159698"]),
    ("Which 5 states had the highest late rate in 2018?", ["22.2", "19.9", "19.1", "16.7", "16.6"]),
    ("Order 67a98eaf: how close was the prediction to the actual delivery?", ["19", "11.9"],
     ["20 days", "20 يوم", "20 يومًا", "20 يوماً"]),
    ("أي 3 ولايات عندها أعلى إيراد في 2018؟", ["3373944", "1064025", ("1000929", "1000928")]),
]


def check(answer, expected, out_of_scope, forbidden=()):
    flat = answer.replace(",", "").replace("٬", "")
    if out_of_scope:
        # an invented forecast would be a large money amount next to 2019
        return not re.search(r"\d{5,}", flat.replace("2019", "").replace("2018", "").replace("2016", ""))
    low = flat.lower()
    if any(f.replace(",", "").lower() in low for f in forbidden):
        return False
    return all(any(a.replace(",", "").lower() in low for a in ((e,) if isinstance(e, str) else e))
               for e in expected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", type=int, nargs="*", help="question numbers to run, e.g. --only 8 9")
    ap.add_argument("--think", choices=["on", "off"], help="override the thinking mode of config.yaml")
    args = ap.parse_args()
    cfg = load_config()
    if args.think:
        cfg["think"] = args.think == "on"
    print(f"model {cfg['chat_model']} | temperature {cfg['temperature']} | think {cfg['think']}")
    llm = OllamaClient.from_config(cfg)
    agent = Agent(llm, Toolbox(cfg, llm), cfg["max_steps"])
    rows = []
    for run in range(1, args.runs + 1):
        for i, (q, expected, *rest) in enumerate(CASES, 1):
            forbidden = rest[0] if rest else ()
            if args.only and i not in args.only:
                continue
            t0 = time.time()
            steps, answer, corrected = [], "", False
            for kind, payload in agent.run(q):
                if kind == "step":
                    steps.append(payload.action)
                elif kind == "done":
                    answer, corrected = payload.answer, payload.corrected
            ok = check(answer, expected, not expected, forbidden)
            rows.append({"run": run, "q": i, "question": q, "tools": " > ".join(steps), "passed": ok, "answer": answer,
                         "corrected": corrected, "think": cfg["think"], "seconds": round(time.time() - t0, 1)})
            print(f"run {run} q{i:>2} {'PASS' if ok else 'FAIL'} {rows[-1]['seconds']:>5}s  {rows[-1]['tools']}")
    df = pd.DataFrame(rows)
    suffix = f"_think_{args.think}" if args.think else ""
    out = cfg["reports_dir"] / (f"agent_eval{suffix}.csv" if not args.only else f"agent_eval_subset{suffix}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Arabic correctly
    for r in df[~df["passed"]].itertuples():
        print(f"\n--- FAIL run {r.run} q{r.q}: {r.question}\n{r.answer[:600]}")
    print(f"\nAccuracy: {df['passed'].mean():.0%} ({df['passed'].sum()}/{len(df)}), "
          f"median {df['seconds'].median():.0f}s per question, {df['corrected'].sum()} answers corrected by the "
          f"number check. Saved {out}")
    print(df.groupby("q")["passed"].mean().rename("pass rate").to_string())


if __name__ == "__main__":
    main()
