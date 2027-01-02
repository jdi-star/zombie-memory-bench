"""NeuralProvenanceGraphMemory (v2.0-proto) — Decoupled Zero-LLM-Write Provenance Layer.

Replaces the slow, backbone-sensitive write-time LLM JSON prompt in ProvenanceGraphMemory
with a dedicated, lightweight multilingual NLI cross-encoder (~280M, e.g. mDeBERTa-v3-base-xnli):
  - Zero LLM calls at write-time (~100x faster ingestion on GPU, deterministic probabilities).
  - Completely decoupled from the chat LLM backbone (eliminates Llama-3.1-8B / Qwen-14B
    write-time over-invalidation while keeping identical Root Preservation & Zombie-Pointer
    Redirection under strict top_k=4).

Decision rule for each active candidate `c` with cosine similarity >= `sim_threshold` (0.80):
  1. `p_contra = NLI(premise=new_text, hypothesis=c.text)["contradiction"]` (unidirectional).
  2. If `p_contra >= contra_threshold` (0.70) -> `invalidates` (cascades to derived leaves;
     roots remain readable with `[SUPERSEDED -- CHECK NEWER EVENT]` banner).
  3. Else if `sim >= derive_sim_threshold` (0.84) and `p_contra < 0.25` -> `derived_from`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.systems.provenance_graph import LinkDecision, ProvenanceGraphMemory, ProvenanceNode

DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


class MultilingualNLIClassifier:
    """Lazy-loaded multilingual NLI cross-encoder for decoupled provenance edge classification."""

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL, dry_run: bool = False) -> None:
        self.model_name = model_name
        self.dry_run = dry_run
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._con_idx: int = 2

    def _ensure_loaded(self) -> None:
        if self.dry_run or self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self._device)
        self._model.eval()
        id2label = {int(k): v.lower() for k, v in self._model.config.id2label.items()}
        self._con_idx = next(i for i, v in id2label.items() if "contra" in v)

    def contradiction_probs(self, new_text: str, old_texts: list[str]) -> list[float]:
        if not old_texts:
            return []
        if self.dry_run:
            return [0.0] * len(old_texts)
        self._ensure_loaded()
        import torch

        with torch.no_grad():
            enc = self._tokenizer(
                [new_text] * len(old_texts),
                old_texts,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(self._device)
            probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().tolist()
        return [float(p[self._con_idx]) for p in probs]


@dataclass
class NeuralProvenanceGraphMemory(ProvenanceGraphMemory):
    nli_classifier: MultilingualNLIClassifier | None = None
    contra_threshold: float = 0.70
    derive_sim_threshold: float = 0.84
    derive_max_contra: float = 0.25
    _last_candidate_sims: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        super().reset()
        self._last_candidate_sims = {}

    def _classify_links(self, new_text: str, candidates: list[ProvenanceNode]) -> LinkDecision:
        if self.dry_run or not candidates or self.nli_classifier is None:
            return LinkDecision()
        probs = self.nli_classifier.contradiction_probs(new_text, [c.text for c in candidates])
        derived: list[str] = []
        invalidates: list[str] = []
        for cand, p_con in zip(candidates, probs):
            sim = self._last_candidate_sims.get(cand.opaque_id, 0.0)
            if p_con >= self.contra_threshold:
                invalidates.append(cand.opaque_id)
            elif sim >= self.derive_sim_threshold and p_con < self.derive_max_contra:
                derived.append(cand.opaque_id)
        return LinkDecision(derived_from=derived, invalidates=invalidates, partially_updates=[])

    def add(self, doc_id: str, text: str) -> None:
        vec = self.embedder.encode([text], is_query=False)
        new_idx = len(self.nodes)
        opaque_id = self._make_opaque_id(new_idx, text)
        candidates: list[ProvenanceNode] = []
        self._last_candidate_sims = {}

        if self.nodes and self._vectors is not None:
            scores = (self._vectors @ vec[0]).tolist()
            scored_active = [
                (scores[n.idx], n)
                for n in self.nodes
                if n.status in ("active", "partially_superseded") and scores[n.idx] >= self.sim_threshold
            ]
            scored_active.sort(key=lambda x: -x[0])
            top_scored = scored_active[: self.max_candidates]
            candidates = [n for _, n in top_scored]
            self._last_candidate_sims = {n.opaque_id: float(sc) for sc, n in top_scored}

        decision = self._classify_links(text, candidates) if candidates else LinkDecision()
        opaque_to_idx = {c.opaque_id: c.idx for c in candidates}
        derived = [opaque_to_idx[oid] for oid in decision.derived_from if oid in opaque_to_idx]
        invalidated = [opaque_to_idx[oid] for oid in decision.invalidates if oid in opaque_to_idx]
        self.edges_derived += len(derived)
        self.edges_invalidates += len(invalidated)

        node = ProvenanceNode(
            idx=new_idx,
            opaque_id=opaque_id,
            doc_id=doc_id,
            text=text,
            status="active",
            derived_from=derived,
        )
        self.nodes.append(node)
        import numpy as np
        self._vectors = vec if self._vectors is None else np.vstack([self._vectors, vec])

        for target_idx in invalidated:
            self._cascade_supersede(target_idx, by_idx=new_idx)
