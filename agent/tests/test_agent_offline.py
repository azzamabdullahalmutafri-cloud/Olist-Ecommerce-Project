"""Offline tests: tools against olist.db and the agent loop with a scripted fake LLM (no Ollama needed).

Run from the project root:  python -m pytest agent/tests -q   (or: python agent/tests/test_agent_offline.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.agent import Agent  # noqa: E402
from agent.config import load_config  # noqa: E402
from agent.tools import Toolbox  # noqa: E402


class FakeLLM:
    def __init__(self, decisions, answer="ok"):
        self.decisions, self.answer, self.calls = list(decisions), answer, []

    def chat(self, messages, schema=None):
        self.calls.append(list(messages))
        return json.dumps(self.decisions.pop(0))

    def chat_stream(self, messages):
        self.calls.append(list(messages))
        words = self.answer.split(" ")
        yield from (w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words))


def _toolbox():
    return Toolbox(load_config(), llm=None)  # llm=None -> keyword search fallback


def test_kpis_match_dashboard():
    text = _toolbox().call("get_kpis", {}).text
    for expected in ["15,735,527", "98,199", "93.2%", "6.8%", "542"]:
        assert expected in text, expected


def test_sql_is_read_only():
    tb = _toolbox()
    assert tb.call("run_sql", {"query": "DELETE FROM fact_orders"}).error
    assert tb.call("run_sql", {"query": "select 1; drop table x"}).error
    assert not tb.call("run_sql", {"query": "select count(*) n from fact_orders"}).error


def test_agent_loop_runs_tools_and_streams_answer():
    llm = FakeLLM([
        {"thought": "need forecast", "action": "get_sales_forecast", "args": {"level": "total", "metric": "revenue"}},
        {"thought": "bad sql first", "action": "run_sql", "args": {"query": "select * from nope"}},
        {"thought": "done", "action": "final_answer", "args": {}},
    ], answer="Next week revenue is about R$ 277,354")
    events = list(Agent(llm, _toolbox()).run("How much revenue next week?"))
    steps = [e[1] for e in events if e[0] == "step"]
    assert [s.action for s in steps] == ["get_sales_forecast", "run_sql"]
    assert "277,354" in steps[0].result.text and steps[1].result.error
    assert events[-1][0] == "done" and "277,354" in events[-1][1].answer
    # the error observation was fed back to the model
    assert "ERROR" in llm.calls[2][-1]["content"]


def test_invalid_json_is_recovered():
    class Garbage(FakeLLM):
        def chat(self, messages, schema=None):
            self.calls.append(list(messages))
            return "not json" if len(self.calls) == 1 else json.dumps(
                {"thought": "", "action": "final_answer", "args": {}})
    events = list(Agent(Garbage([]), _toolbox()).run("hi"))
    assert events[-1][0] == "done"


def test_grouped_kpis_follow_the_dashboard_rules():
    tb = _toolbox()
    months = tb.call("get_kpis", {"group_by": "month", "sort_by": "revenue", "top": 3})
    assert not months.error
    assert list(months.table["month"]) == ["2017-11", "2018-04", "2018-03"]
    assert "1,172,191.68" in months.text and "1,179,144" not in months.text   # canceled orders left out
    states = tb.call("get_kpis", {"group_by": "state", "sort_by": "late rate", "top": 5,
                                  "start_date": "2018-01-01", "end_date": "2018-12-31"})
    assert list(states.table["state"]) == ["AL", "MA", "CE", "PI", "PA"]    # delivered orders only
    assert "22.2%" in states.text
    assert tb.call("get_kpis", {"group_by": "city"}).error


def test_order_delay_gives_ready_numbers():
    tb = _toolbox()
    risky = tb.call("get_order_delay", {"order_id": "1f5d6297"}).text
    assert "-4.6 days" in risky and "-8.71" in risky and "FLAGGED" in risky
    assert "no deliveries to the customer's state in the last 14 days" in risky
    done = tb.call("get_order_delay", {"order_id": "67a98eaf"}).text
    assert "19 days before the promised date" in done and "missed by 0.1 days" in done


def test_number_check_catches_numbers_not_in_the_data():
    from agent.agent import unsupported_numbers
    tb = _toolbox()
    obs = [tb.call("get_order_delay", {"order_id": "67a98eaf"}).text]
    assert unsupported_numbers("It arrived 23 days early.", obs) == ["23"]
    assert unsupported_numbers("It arrived 19 days early; P50 11.9 days, missed by 0.1 days.", obs) == []
    fc = [tb.call("get_sales_forecast", {}).text]
    assert unsupported_numbers("الإيراد المتوقع 277,354 ريال، WAPE 8.5% في 2018-08-20", fc) == []
    assert unsupported_numbers("Expected revenue R$ 275,728", fc) == ["275,728"]


def test_agent_rewrites_an_answer_with_a_wrong_number():
    llm = FakeLLM([
        {"thought": "", "action": "get_order_delay", "args": {"order_id": "67a98eaf"}},
        {"thought": "", "action": "final_answer", "args": {}},
        "It arrived 19 days before the promised date.",          # the rewrite
    ], answer="It arrived 23 days before the promised date.")
    llm.chat = lambda messages, schema=None, _d=llm.decisions: (
        json.dumps(_d.pop(0)) if isinstance(_d[0], dict) else _d.pop(0))
    events = list(Agent(llm, _toolbox()).run("How early was order 67a98eaf?"))
    kinds = [e[0] for e in events]
    assert "revised" in kinds
    run = events[-1][1]
    assert run.corrected and "19 days" in run.answer and run.first_answer.startswith("It arrived 23")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
