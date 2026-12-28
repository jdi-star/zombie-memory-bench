"""Modèle d'embeddings multilingue unique partagé entre RAG simple et Mem0."""
from __future__ import annotations

import os
import numpy as np

DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")


class MultilingualEmbedder:
    """Wrapper léger garantissant le même espace vectoriel pour RAG et Mem0."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, dry_run: bool = False):
        self.model_name = model_name
        self.dry_run = dry_run
        self._model = None

    def _load(self):
        if self._model is None and not self.dry_run:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if self.dry_run:
            # Vecteur déterministe par sac de trigrammes pour tests hors ligne
            vecs = []
            for t in texts:
                v = np.zeros(128, dtype=np.float32)
                s = t.lower()
                for i in range(max(1, len(s) - 2)):
                    v[hash(s[i:i+3]) % 128] += 1.0
                norm = np.linalg.norm(v) or 1.0
                vecs.append(v / norm)
            return np.vstack(vecs)

        self._load()
        prefix = "query: " if (is_query and "e5" in self.model_name.lower()) else (
            "passage: " if "e5" in self.model_name.lower() else ""
        )
        prepared = [f"{prefix}{t}" for t in texts]
        emb = self._model.encode(prepared, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)
