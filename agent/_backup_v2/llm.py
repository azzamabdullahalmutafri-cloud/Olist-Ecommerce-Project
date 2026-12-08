"""Minimal Ollama client: chat (optionally JSON-schema constrained, optionally streamed) and embeddings."""
import json

import numpy as np
import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url, chat_model, embed_model, think=False, temperature=0.2,
                 num_ctx=16384, timeout=900):
        self.url = url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.think = think
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["ollama_url"], cfg["chat_model"], cfg["embed_model"], cfg["think"],
                   cfg["temperature"], cfg["num_ctx"])

    # ------------------------------------------------------------------ status
    def health(self):
        """Return {'ok', 'models', 'missing', 'error'} without raising."""
        try:
            r = requests.get(f"{self.url}/api/tags", timeout=5)
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
        except Exception as exc:  # noqa: BLE001 - shown to the user as-is
            return {"ok": False, "models": [], "missing": [self.chat_model, self.embed_model],
                    "error": str(exc)}

        def present(model):
            base = model if ":" in model else f"{model}:latest"
            return model in names or base in names

        missing = [m for m in (self.chat_model, self.embed_model) if not present(m)]
        return {"ok": not missing, "models": names, "missing": missing, "error": None}

    # -------------------------------------------------------------------- chat
    def _payload(self, messages, schema, stream):
        payload = {"model": self.chat_model, "messages": messages, "stream": stream,
                   "options": {"temperature": self.temperature, "num_ctx": self.num_ctx}}
        if schema is not None:
            payload["format"] = schema
        if self.think is not None:
            payload["think"] = bool(self.think)
        return payload

    def chat(self, messages, schema=None):
        """Single, non-streamed reply. Returns the message text."""
        try:
            r = requests.post(f"{self.url}/api/chat", json=self._payload(messages, schema, False),
                              timeout=self.timeout)
        except requests.RequestException as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.url}: {exc}") from exc
        if r.status_code != 200:
            raise OllamaError(f"Ollama error {r.status_code}: {r.text[:300]}")
        return r.json()["message"].get("content", "")

    def chat_stream(self, messages):
        """Yield text chunks of a streamed reply."""
        try:
            with requests.post(f"{self.url}/api/chat", json=self._payload(messages, None, True),
                               stream=True, timeout=self.timeout) as r:
                if r.status_code != 200:
                    raise OllamaError(f"Ollama error {r.status_code}: {r.text[:300]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        yield text
                    if chunk.get("done"):
                        break
        except requests.RequestException as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.url}: {exc}") from exc

    # -------------------------------------------------------------- embeddings
    def embed(self, texts, batch_size=32, progress=None):
        """Embed a list of texts; returns L2-normalised float32 array (n, dim)."""
        out = []
        for start in range(0, len(texts), batch_size):
            batch = [t[:2000] if t else " " for t in texts[start:start + batch_size]]
            try:
                r = requests.post(f"{self.url}/api/embed", timeout=self.timeout,
                                  json={"model": self.embed_model, "input": batch, "truncate": True})
            except requests.RequestException as exc:
                raise OllamaError(f"Cannot reach Ollama at {self.url}: {exc}") from exc
            if r.status_code != 200:
                raise OllamaError(f"Embedding error {r.status_code}: {r.text[:300]}")
            out.extend(r.json()["embeddings"])
            if progress:
                progress(min(start + batch_size, len(texts)), len(texts))
        vecs = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)
