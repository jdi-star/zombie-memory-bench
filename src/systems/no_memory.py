"""Baseline `no_memory` (exigée par l'audit Codex Astra P0).

Ne stocke rien et renvoie toujours une liste vide `[]` à `search()`.
Prouve empiriquement que `qwen2.5:7b` ne peut pas résoudre le benchmark sans mémoire
(vérifie l'absence de fuite lexicale ou de biais de longueur dans les options QCM).
"""
from __future__ import annotations

from dataclasses import dataclass
from src.schema import ItemMemoire


@dataclass
class NoMemoryBaseline:
    def reset(self) -> None:
        return None

    def add(self, doc_id: str, text: str) -> None:
        return None

    def dump(self) -> list[ItemMemoire]:
        return []

    def search(self, query: str, top_k: int = 4) -> list[ItemMemoire]:
        return []
