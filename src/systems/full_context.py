"""Baseline borne supérieure `full_context` : injecte toute la mémoire dans le prompt SLM.

Objectif scientifique (recommandation revue adversariale DeepSeek) :
Séparer le goulot d'étranglement de récupération (`top_k=4` face aux 24 distracteurs)
du goulot de raisonnement du SLM (`qwen2.5:7b`) quand t0, t1 et t2 sont tous visibles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.schema import ItemMemoire


@dataclass
class FullContextMemory:
    items: list[ItemMemoire] = field(default_factory=list)

    def reset(self) -> None:
        self.items = []

    def add(self, doc_id: str, text: str) -> None:
        self.items.append(ItemMemoire(doc_id=doc_id, text=text))

    def dump(self) -> list[ItemMemoire]:
        return list(self.items)

    def search(self, query: str, top_k: int = 4) -> list[ItemMemoire]:
        # Retourne intentionnellement TOUT le store (borne supérieure sans filtrage retrieval)
        return list(self.items)
