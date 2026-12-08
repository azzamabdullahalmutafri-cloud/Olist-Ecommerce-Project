"""Build the RAG indexes (run once, and again after the data or dashboards change).

Usage (from the project root, with Ollama running):
    python -m agent.build_knowledge            # docs + dashboards + all reviews
    python -m agent.build_knowledge --docs-only
    python -m agent.build_knowledge --reviews-limit 5000   # quick test
"""
import argparse
import json
import sys
import time
from datetime import datetime

import pandas as pd

from agent.config import load_config
from agent.knowledge import VectorIndex, build_docs, build_review_frame
from agent.llm import OllamaClient


def progress_bar(label):
    start = time.time()

    def show(done, total):
        pct = done / total
        eta = (time.time() - start) / max(pct, 1e-9) * (1 - pct)
        sys.stdout.write(f"\r  {label}: {done:,}/{total:,} ({pct:.0%}) ~{eta:,.0f}s left   ")
        sys.stdout.flush()
        if done == total:
            sys.stdout.write("\n")
    return show


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs-only", action="store_true")
    ap.add_argument("--reviews-limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    llm = OllamaClient.from_config(cfg)
    status = llm.health()
    if status["error"]:
        sys.exit(f"Ollama is not reachable at {cfg['ollama_url']}: {status['error']}\n"
                 "Start Ollama (it runs in the system tray) and try again.")
    if cfg["embed_model"] in status["missing"]:
        sys.exit(f"Embedding model missing. Run:  ollama pull {cfg['embed_model']}")

    manifest = {"embed_model": cfg["embed_model"], "built_at": datetime.now().isoformat(timespec="seconds")}
    old_manifest = cfg["index_dir"] / "manifest.json"
    if args.docs_only and old_manifest.exists():
        # --docs-only keeps the reviews index, so keep its count in the manifest too
        previous = json.loads(old_manifest.read_text(encoding="utf-8"))
        if "reviews" in previous:
            manifest["reviews"] = previous["reviews"]

    docs = build_docs(cfg)
    print(f"Docs: {len(docs)} chunks (readable copy in {cfg['knowledge_dir'] / 'generated'})")
    meta = pd.DataFrame([d.__dict__ for d in docs])
    vecs = llm.embed((meta["title"] + "\n" + meta["text"]).tolist(), batch_size=16,
                     progress=progress_bar("embedding docs"))
    VectorIndex(vecs, meta).save(cfg["index_dir"], "docs")
    manifest["docs"] = len(meta)

    if not args.docs_only:
        reviews = build_review_frame(cfg["db_path"])
        if args.reviews_limit:
            reviews = reviews.sample(min(args.reviews_limit, len(reviews)), random_state=42)
        print(f"Reviews: {len(reviews):,} written comments")
        vecs = llm.embed(reviews["text"].tolist(), batch_size=64, progress=progress_bar("embedding reviews"))
        VectorIndex(vecs, reviews).save(cfg["index_dir"], "reviews")
        manifest["reviews"] = len(reviews)

    manifest["dim"] = int(vecs.shape[1])
    (cfg["index_dir"] / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved index to {cfg['index_dir']}: {manifest}")


if __name__ == "__main__":
    main()
