"""Baseline `rag_recency` (exigée par la relecture adversariale #2 DeepSeek).

Même embedder multilingue (`e5-small`) et même budget strict (`top_k=4`) que `SimpleRAG`
et `ProvenanceGraph`, mais applique un boost chronologique déterministe basé sur les dates ISO
`[YYYY-MM-DD]` présentes dans les souvenirs :
    final_score = cosine_sim + recency_weight * normalized_recency
Zéro appel SLM à l'écriture, zéro graphe de provenance.
Permet de tester rigoureusement « Provenance vs Récence naïve ».
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
import numpy as np

from src.embeddings import MultilingualEmbedder
from src.schema import ItemMemoire

_ISO_RE = re.compile(r"\[(\d{4}-\d{2}-\d{2})\]")


def _extract_ordinal(text: str) -> int | None:
    m = _ISO_RE.search(text)
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1)).toordinal()
    except ValueError:
        return None


@dataclass
class RecencyRAGMemory:
    embedder: MultilingualEmbedder
    recency_weight: float = 0.15
    items: list[ItemMemoire] = field(default_factory=list)
    _ordinals: list[int | None] = field(default_factory=list)
    _vectors: np.ndarray | None = None

    def reset(self) -> None:
        self.items = []
        self._ordinals = []
        self._vectors = None

    def add(self, doc_id: str, text: str) -> None:
        vec = self.embedder.encode([text], is_query=False)
        self.items.append(ItemMemoire(doc_id=doc_id, text=text))
        self._ordinals.append(_extract_ordinal(text))
        self._vectors = vec if self._vectors is None else np.vstack([self._vectors, vec])

    def dump(self) -> list[ItemMemoire]:
        return list(self.items)

    def search(self, query: str, top_k: int = 4) -> list[ItemMemoire]:
        if not self.items or self._vectors is None:
            return []
        q_vec = self.embedder.encode([query], is_query=True)[0]
        sims = (self._vectors @ q_vec).tolist()

        valid_ords = [o for o in self._ordinals if o is not None]
        if valid_ords and max(valid_ords) > min(valid_ords):
            lo, hi = min(valid_ords), max(valid_ords)
            span = float(hi - lo)
            recencies = [((o - lo) / span) if o is not None else 0.0 for o in self._ordinals]
        else:
            recencies = [0.0] * len(self.items)

        combined = [sims[i] + self.recency_weight * recencies[i] for i in range(len(self.items))]
        ranked = sorted(range(len(self.items)), key=lambda i: -combined[i])[:top_k]
        return [
            ItemMemoire(
                doc_id=self.items[i].doc_id,
                text=self.items[i].text,
                score=round(float(combined[i]), 4),
            )
            for i in ranked
        ]
