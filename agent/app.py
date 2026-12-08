"""Streamlit chat app for the Olist analytics agent.

Run from the project root:   streamlit run agent/app.py
Needs Ollama running with the models in config.yaml (agent section).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.agent import Agent  # noqa: E402
from agent.config import load_config  # noqa: E402
from agent.llm import OllamaClient, OllamaError  # noqa: E402
from agent.tools import Toolbox  # noqa: E402

st.set_page_config(page_title="Olist AI Analyst", page_icon="📦", layout="wide")
# Arabic and English in the same chat: let each paragraph pick its own direction.
st.markdown("""<style>
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li,
[data-testid="stChatInput"] textarea {unicode-bidi: plaintext; text-align: start;}
</style>""", unsafe_allow_html=True)

EXAMPLES = [
    "كم الإيراد المتوقع الأسبوع القادم وكم دقة النموذج؟",
    "وش أكثر شي يشتكي منه العملاء في الطلبات المتأخرة في ولاية RJ؟",
    "اشرح لي كيف يحدد النموذج الطلبات المعرضة لخطر التأخير",
    "Which 5 states had the highest late rate in 2018?",
    "Why is order 1f5d6297 flagged at risk?",
    "How is On-Time % calculated in the Power BI dashboard?",
]


@st.cache_resource(show_spinner="Loading the agent...")
def load_agent():
    cfg = load_config()
    llm = OllamaClient.from_config(cfg)
    toolbox = Toolbox(cfg, llm)
    return cfg, llm, toolbox, Agent(llm, toolbox, cfg["max_steps"])


def manifest(cfg):
    path = cfg["index_dir"] / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def render_step(container, step):
    icon = "⚠️" if step["error"] else "🔧"
    container.markdown(f"{icon} **{step['action']}** `{json.dumps(step['args'], ensure_ascii=False)}`")
    if step.get("thought"):
        container.caption(step["thought"])
    if step.get("table") is not None:
        container.dataframe(pd.DataFrame(step["table"]), width="stretch", hide_index=True)
    else:
        container.code(step["text"][:1500], language="text")


def step_record(step):
    r = step.result
    table = r.table.astype(str).to_dict("records") if r.table is not None and not r.table.empty else None
    return {"action": step.action, "args": step.args, "thought": step.thought, "text": r.text,
            "table": table, "error": r.error, "sources": r.sources}


cfg, llm, toolbox, agent = load_agent()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📦 Olist AI Analyst")
    st.caption(f"Local LLM: **{cfg['chat_model']}** · embeddings: **{cfg['embed_model']}** via Ollama")
    health = llm.health()
    if health["error"]:
        st.error(f"Ollama is not running at {cfg['ollama_url']}.\n\nStart Ollama, then refresh this page.")
    elif health["missing"]:
        st.warning("Missing models. Run in a terminal:\n\n" + "\n\n".join(f"`ollama pull {m}`" for m in health["missing"]))
    else:
        st.success("Ollama connected")
    m = manifest(cfg)
    if m:
        st.info(f"RAG index: {m.get('docs', 0)} doc passages · {m.get('reviews', 0):,} reviews "
                f"(built {m['built_at'][:16].replace('T', ' ')})")
    else:
        st.warning("RAG index not built yet (using keyword search). Run:\n\n`python -m agent.build_knowledge`")
    show_steps = st.toggle("Show agent steps", value=True)
    st.subheader("Try asking")
    for q in EXAMPLES:
        if st.button(q, width="stretch"):
            st.session_state.pending = q
    if st.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------- chat
st.session_state.setdefault("messages", [])
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and show_steps and msg.get("steps"):
            with st.expander(f"Agent steps ({len(msg['steps'])})"):
                for s in msg["steps"]:
                    render_step(st, s)
        st.markdown(msg["content"])
        if msg.get("note"):
            st.caption(msg["note"])

prompt = st.chat_input("Ask about sales, delivery delays, forecasts, reviews or the dashboards…")
prompt = prompt or st.session_state.pop("pending", None)

if prompt:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps, answer = [], ""
        try:
            events = agent.run(prompt, history)
            status = st.status("Thinking…", expanded=show_steps)
            first = None
            for kind, payload in events:
                if kind == "step":
                    rec = step_record(payload)
                    steps.append(rec)
                    status.update(label=f"Step {len(steps)}: {rec['action']}")
                    render_step(status, rec)
                elif kind == "token":
                    first = payload
                    break
            status.update(label=f"Done · {len(steps)} tool call(s)", state="complete", expanded=False)

            final = {}

            def stream():
                if first:
                    yield first
                for kind, payload in events:
                    if kind == "token":
                        yield payload
                    elif kind in ("revised", "done"):
                        final[kind] = payload

            box = st.empty()
            with box.container():
                answer = st.write_stream(stream())
            run = final.get("revised")
            if run is not None:
                # the number check found numbers that are not in the tool results: show the rewritten answer
                answer = run.answer
                box.markdown(answer)
                note = "⚠️ Corrected: a number in the first answer did not match the data."
                if run.unsupported:
                    note += " Still not found in the data: " + ", ".join(run.unsupported)
                st.caption(note)
                st.session_state.last_note = note
            sources = {f"{s['title']}" for st_ in steps for s in st_.get("sources", []) if s["source"] != "reviews"}
            if sources:
                st.caption("Sources: " + " · ".join(sorted(sources)))
        except OllamaError as exc:
            answer = f"⚠️ {exc}"
            st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer or "", "steps": steps,
                                      "note": st.session_state.pop("last_note", None)})
