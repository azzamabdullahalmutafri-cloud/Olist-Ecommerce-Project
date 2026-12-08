"""Evaluate the agent with the real local LLM (Ollama must be running).

    python -m agent.eval_agent            # 11 questions x 3 runs
    python -m agent.eval_agent --runs 1
    python -m agent.eval_agent --only 8 --runs 3   # re-test single questions

A question passes when the answer contains every expected item (commas ignored; an item given as a
tuple passes if any of its alternatives appears) and, for the
out-of-scope question, contains no invented number. Results are saved to reports_v2/agent_eval.csv.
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
    ("Why is order 1f5d6297 flagged at risk?", [("history", "historical"), ("SC", "Santa Catarina")]),
    ("وش أكثر شي يشتكي منه العملاء في الطلبات المتأخرة في RJ؟", ["RJ"]),
    ("ما هي أكثر 3 ولايات في عدد الطلبات؟", ["41746", "12852", "11635"]),
    ("كم الإيراد المتوقع في ديسمبر 2019؟", []),   # must refuse: no number for 2019
]


def check(answer, expected, out_of_scope):
    flat = answer.replace(",", "").replace("٬", "")
    if out_of_scope:
        # an invented forecast would be a large money amount next to 2019
        return not re.search(r"\d{5,}", flat.replace("2019", "").replace("2018", "").replace("2016", ""))
    low = flat.lower()
    return all(any(a.replace(",", "").lower() in low for a in ((e,) if isinstance(e, str) else e))
               for e in expected)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", type=int, nargs="*", help="question numbers to run, e.g. --only 8 9")
    args = ap.parse_args()
    cfg = load_config()
    llm = OllamaClient.from_config(cfg)
    agent = Agent(llm, Toolbox(cfg, llm), cfg["max_steps"])
    rows = []
    for run in range(1, args.runs + 1):
        for i, (q, expected) in enumerate(CASES, 1):
            if args.only and i not in args.only:
                continue
            t0 = time.time()
            steps, answer = [], ""
            for kind, payload in agent.run(q):
                if kind == "step":
                    steps.append(payload.action)
                elif kind == "done":
                    answer = payload.answer
            ok = check(answer, expected, not expected)
            rows.append({"run": run, "q": i, "question": q, "tools": " > ".join(steps), "passed": ok, "answer": answer,
                         "seconds": round(time.time() - t0, 1)})
            print(f"run {run} q{i:>2} {'PASS' if ok else 'FAIL'} {rows[-1]['seconds']:>5}s  {rows[-1]['tools']}")
    df = pd.DataFrame(rows)
    out = cfg["reports_dir"] / ("agent_eval.csv" if not args.only else "agent_eval_subset.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Arabic correctly
    for r in df[~df["passed"]].itertuples():
        print(f"\n--- FAIL run {r.run} q{r.q}: {r.question}\n{r.answer[:600]}")
    print(f"\nAccuracy: {df['passed'].mean():.0%} ({df['passed'].sum()}/{len(df)}), "
          f"median {df['seconds'].median():.0f}s per question. Saved {out}")
    print(df.groupby("q")["passed"].mean().rename("pass rate").to_string())


if __name__ == "__main__":
    main()
