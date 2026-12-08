"""Load the `agent` section of config.yaml (paths are resolved from the project root)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "ollama_url": "http://localhost:11434",
    "chat_model": "gemma4:26b",
    "embed_model": "bge-m3",
    "think": False,
    "temperature": 0.0,   # 0 = always the most likely words: fewer guesses
    "num_ctx": 16384,
    "max_steps": 6,
    "sql_row_limit": 200,
    "sql_timeout_s": 15,
    "index_dir": "agent/index",
    "knowledge_dir": "agent/knowledge",
    "powerbi_project": "powerbi/olist_dashboard",
}


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = {**DEFAULTS, **(raw.get("agent") or {})}
    # The agent reads the v2 outputs (notebooks/V2). They are set here and not in paths: of config.yaml,
    # because the pipeline/ scripts use paths: and must not write over the v2 database.
    # To point the agent somewhere else, add db_path / reports_dir / models_dir under agent: in config.yaml.
    cfg["db_path"] = ROOT / cfg.get("db_path", "data/processed_v2/olist.db")
    cfg["reports_dir"] = ROOT / cfg.get("reports_dir", "reports_v2")
    cfg["models_dir"] = ROOT / cfg.get("models_dir", "models_v2")
    cfg["powerbi_data"] = ROOT / "powerbi" / "data"
    for key in ("index_dir", "knowledge_dir", "powerbi_project"):
        cfg[key] = ROOT / cfg[key]
    return cfg
