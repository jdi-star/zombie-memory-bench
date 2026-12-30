"""Adaptateur Mem0 configuré avec le MÊME SLM et le MÊME embedder multilingue.

Initialise une SEULE instance Mem0 par run (évite le verrou Qdrant interne sur
`~/.mem0/migrations_qdrant` et le rechargement répété de l'embedder), et isole
chaque essai via un `user_id` unique par `reset()`.
"""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from src.schema import ItemMemoire


def _infer_embed_dims(model_name: str) -> int:
    low = model_name.lower()
    if "bge-m3" in low or "e5-large" in low:
        return 1024
    if "e5-base" in low:
        return 768
    return 384  # intfloat/multilingual-e5-small, MiniLM-L12-v2


@dataclass
class Mem0MemoryAdapter:
    slm_model: str
    slm_base_url: str
    slm_api_key: str
    embed_model: str
    user_id: str = "pilot_bench_0"
    _trial_idx: int = field(default=0, init=False, repr=False)
    _mem: object | None = field(default=None, init=False, repr=False)
    _qdrant_dir: str | None = field(default=None, init=False, repr=False)

    def _cleanup_dir(self) -> None:
        if self._mem is not None:
            try:
                vs = getattr(self._mem, "vector_store", None)
                client = getattr(vs, "client", None)
                if client is not None and hasattr(client, "close"):
                    client.close()
            except Exception:
                pass
            self._mem = None
        if self._qdrant_dir and Path(self._qdrant_dir).exists():
            shutil.rmtree(self._qdrant_dir, ignore_errors=True)
        self._qdrant_dir = None

    def _ensure_init(self) -> None:
        if self._mem is not None:
            return
        from mem0 import Memory

        self._qdrant_dir = tempfile.mkdtemp(prefix="mem0_qdrant_")
        dims = _infer_embed_dims(self.embed_model)
        config = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": self.slm_model,
                    "api_key": self.slm_api_key,
                    "openai_base_url": self.slm_base_url,
                    "temperature": 0.0,
                },
            },
            "embedder": {
                "provider": "huggingface",
                "config": {
                    "model": self.embed_model,
                    "embedding_dims": dims,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": f"zmb_{Path(self._qdrant_dir).name}",
                    "path": self._qdrant_dir,
                    "on_disk": False,
                    "embedding_model_dims": dims,
                },
            },
        }
        self._mem = Memory.from_config(config)

    def reset(self) -> None:
        self._ensure_init()
        self._trial_idx += 1
        self.user_id = f"pilot_bench_t{self._trial_idx}"

    def add(self, doc_id: str, text: str) -> None:
        self._ensure_init()
        for attempt in range(2):
            try:
                self._mem.add(text, user_id=self.user_id, metadata={"source_doc_id": doc_id})
                return
            except (AttributeError, ValueError, KeyError, TypeError) as exc:
                # mem0ai v1 can crash when a 7B SLM returns malformed internal JSON (e.g. list[str] instead of list[dict])
                if attempt == 1:
                    print(f"[mem0_warn] add failed on {doc_id} ({type(exc).__name__}: {exc}) — falling back to infer=False", flush=True)
                    try:
                        self._mem.add(text, user_id=self.user_id, metadata={"source_doc_id": doc_id}, infer=False)
                    except Exception as exc2:
                        print(f"[mem0_err] raw add also failed on {doc_id}: {exc2}", flush=True)

    def dump(self) -> list[ItemMemoire]:
        if self._mem is None:
            return []
        try:
            res = self._mem.get_all(filters={"user_id": self.user_id})
        except TypeError:
            res = self._mem.get_all(user_id=self.user_id)
        items = res.get("results", res) if isinstance(res, dict) else res
        out: list[ItemMemoire] = []
        for idx, m in enumerate(items):
            if isinstance(m, dict):
                mid = str(m.get("id", f"mem0_{idx}"))
                txt = str(m.get("memory", m))
                out.append(ItemMemoire(doc_id=mid, text=txt))
            else:
                out.append(ItemMemoire(doc_id=f"mem0_{idx}", text=str(m)))
        return out

    def search(self, query: str, top_k: int = 4) -> list[ItemMemoire]:
        if self._mem is None:
            return []
        try:
            res = self._mem.search(query, filters={"user_id": self.user_id}, limit=top_k)
        except TypeError:
            res = self._mem.search(query, user_id=self.user_id, limit=top_k)
        items = res.get("results", res) if isinstance(res, dict) else res
        items = list(items)[:top_k]
        out: list[ItemMemoire] = []
        for idx, m in enumerate(items):
            if isinstance(m, dict):
                mid = str(m.get("id", f"mem0_{idx}"))
                txt = str(m.get("memory", m))
                sc = float(m["score"]) if "score" in m and m["score"] is not None else None
                out.append(ItemMemoire(doc_id=mid, text=txt, score=round(sc, 4) if sc is not None else None))
            else:
                out.append(ItemMemoire(doc_id=f"mem0_{idx}", text=str(m)))
        return out
