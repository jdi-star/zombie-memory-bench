"""Baseline RAG vectoriel simple avec IDs exacts de provenance et scores cosine."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from src.embeddings import MultilingualEmbedder
from src.schema import ItemMemoire


@dataclass
class SimpleRAGMemory:
    embedder: MultilingualEmbedder
    entries: list[tuple[str, str]] = field(default_factory=list)
    _vectors: np.ndarray | None = None

    def reset(self) -> None:
        self.entries = []
        self._vectors = None

    def add(self, doc_id: str, text: str) -> None:
        self.entries.append((doc_id, text))
        vec = self.embedder.encode([text], is_query=False)
        self._vectors = vec if self._vectors is None else np.vstack([self._vectors, vec])

    def dump(self) -> list[ItemMemoire]:
        return [ItemMemoire(doc_id=did, text=txt) for did, txt in self.entries]

    def search(self, query: str, top_k: int = 4) -> list[ItemMemoire]:
        if not self.entries or self._vectors is None:
            return []
        q_vec = self.embedder.encode([query], is_query=True)[0]
        scores = self._vectors @ q_vec
        idx = np.argsort(-scores)[:top_k]
        return [
            ItemMemoire(doc_id=self.entries[i][0], text=self.entries[i][1], score=round(float(scores[i]), 4))
            for i in idx
        ]
