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
        yield from self.answer.split(" ")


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
