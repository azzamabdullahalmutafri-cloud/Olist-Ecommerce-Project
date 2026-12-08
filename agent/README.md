# Olist AI Analyst (agent)

A local, private AI agent that answers questions about the Olist project in Arabic or English.
It runs Gemma 4 26B through Ollama, calls tools on the project data and models, and uses RAG
(retrieval-augmented generation) over three sources:

| Source | What it contains |
|---|---|
| Project docs | `knowledge/project_overview.md`, model metrics, EDA findings, data dictionary |
| Dashboards | Every Power BI page (visuals and fields) and every DAX measure, read from `powerbi/olist_dashboard.pbip` |
| Customer reviews | ~40K written review comments (Portuguese) with state, category, stars and delivery status |

## How it works
1. The question goes to Gemma 4 with the list of tools. Each step the model answers with JSON
   `{thought, action, args}`, constrained by a JSON schema (Ollama structured outputs), so the
   agent does not depend on native tool-call parsing.
2. The chosen tool runs and its result is sent back as an observation (errors too, so the model can fix a bad SQL query).
3. When the model chooses `final_answer`, a second streamed call writes the answer from the observations only.

Tools: `get_kpis`, `get_sales_forecast`, `get_model_performance`, `get_order_delay`, `list_at_risk_orders`, `search_docs`,
`search_reviews`, `get_schema`, `run_sql` (read-only: one SELECT, SQLite opened in read-only mode, row limit and timeout).

`search_docs` uses hybrid retrieval (semantic + keyword, reciprocal rank fusion); headline model accuracy
comes from `get_model_performance`, computed from the data, so it never depends on retrieval.

Embeddings: `bge-m3` (multilingual, so Arabic or English questions find Portuguese reviews).
The index is a NumPy matrix + parquet metadata in `agent/index/`; review searches filter by metadata first, then rank by cosine similarity.

## Setup (Windows)
```powershell
# 1. Ollama: install from https://ollama.com, then
ollama pull gemma4:26b
ollama pull bge-m3

# 2. Python packages (inside the project venv)
.\.venv\Scripts\python.exe -m pip install streamlit requests tabulate pytest

# 3. Build the RAG index (about 40K reviews; rerun after data or dashboard changes)
.\.venv\Scripts\python.exe -m agent.build_knowledge

# 4. Start the app
.\start_agent.ps1
```

## Settings
`config.yaml` -> `agent:` (Ollama URL, models, thinking mode, context size, max steps, SQL limits). The agent reads `data/processed_v2/olist.db` and `reports_v2/` by default; to change this, add `db_path` / `reports_dir` under `agent:`.
If the GPU runs out of memory, lower `num_ctx` (for example 8192).

## Tests
`python -m pytest agent/tests -q` runs the tools against `olist.db` and the agent loop with a fake LLM (no Ollama needed).

## Evaluation with the real model
`python -m agent.eval_agent --runs 3` asks 15 reference questions (Arabic and English, one per tool, an
out-of-scope question, and 4 questions the agent used to get wrong) and checks the answers against the known
values and known wrong answers. Results go to `reports_v2/agent_eval.csv`. Add `--think on` or `--think off` to
compare the thinking mode (saved as `agent_eval_think_on.csv` / `agent_eval_think_off.csv`).

## Number check
After the answer is written, every number in it is looked up in the tool results (after rounding, or as a
ratio of two of them). If a number is not found, the model rewrites the answer once using only the numbers of
the tool results, and the app shows a short note under the answer.
