"""Parseur de Provenance & Dépendances Canoniques Inter-Langues (Jalon 3 — Notre Méthode).

Principes scientifiques (décontaminé suite à revue adversariale indépendante DeepSeek) :
1. Stockage immuable sans perte : jamais de traduction silencieuse ni de suppression destructive.
2. Prompt générique 100 % agnostique du domaine et des langues : aucun exemple issu des scénarios
   de test (zéro prompt leakage), définition équilibrée entre `derived_from` et `invalidates`.
3. IDs opaques aléatoires (`m_xxxx`) : aucune fuite d'ordre chronologique via des entiers séquentiels.
4. Détection sélective par similarité multilingue (`sim >= sim_threshold`) + garde-fou `max_hop`
   et protection anti-cycles (`visited`) lors de la propagation en cascade.
5. Redirection par pointeur zombie à la requête (`Zombie-Pointer Redirection`) dans un budget
   strict `<= top_k` dédupliqué : un nœud `superseded` n'est jamais renvoyé ; il redirige vers
   son nœud `superseded_by` (événement d'invalidation) et ses `derived_from` encore actifs.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.embeddings import MultilingualEmbedder
from src.schema import ItemMemoire


class LinkDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    derived_from: list[str] = Field(default_factory=list)
    invalidates: list[str] = Field(default_factory=list)


@dataclass
class ProvenanceNode:
    idx: int
    opaque_id: str  # ID opaque aléatoire (aucune fuite d'ordre chronologique)
    doc_id: str     # conservé uniquement pour l'audit, jamais lu par l'algorithme
    text: str
    status: str = "active"  # "active" | "superseded"
    derived_from: list[int] = field(default_factory=list)
    superseded_by: list[int] = field(default_factory=list)


@dataclass
class ProvenanceGraphMemory:
    embedder: MultilingualEmbedder
    slm_model: str
    slm_base_url: str
    slm_api_key: str
    sim_threshold: float = 0.76
    max_candidates: int = 5
    max_hop: int = 3
    seed: int = 42
    dry_run: bool = False
    nodes: list[ProvenanceNode] = field(default_factory=list)
    _vectors: np.ndarray | None = None
    llm_write_calls: int = 0
    edges_derived: int = 0
    edges_invalidates: int = 0

    def reset(self) -> None:
        self.nodes = []
        self._vectors = None
        self.llm_write_calls = 0
        self.edges_derived = 0
        self.edges_invalidates = 0

    def _make_opaque_id(self, idx: int, text: str) -> str:
        digest = hashlib.sha256(f"{self.seed}:{idx}:{text[:32]}".encode("utf-8")).hexdigest()[:6]
        return f"m_{digest}"

    def _classify_links(self, new_text: str, candidates: list[ProvenanceNode]) -> LinkDecision:
        if self.dry_run or not candidates:
            return LinkDecision()
        from openai import OpenAI

        self.llm_write_calls += 1
        client = OpenAI(base_url=self.slm_base_url, api_key=self.slm_api_key)
        cand_lines = "\n".join(f"[{c.opaque_id}] {c.text}" for c in candidates)
        # Prompt 100 % générique, agnostique du domaine et des langues, équilibré entre les 2 relations
        sys_prompt = (
            "You maintain a multilingual provenance memory graph. "
            "Given a NEW entry and a list of existing ACTIVE entries with opaque IDs (e.g. m_1a2b3c), "
            "classify two directed relations regardless of language:\n"
            "1. 'derived_from': opaque IDs of existing entries that the NEW entry summarizes, applies, "
            "specializes, or depends on as a source rule or premise.\n"
            "2. 'invalidates': opaque IDs of existing entries whose statement, instruction, or premise "
            "is directly contradicted, replaced, or rendered no longer valid by the NEW entry.\n"
            "Be conservative: only output an ID when the relation is clearly supported by the text. "
            "Do not invalidate an entry that remains valid or still defines a valid fallback option. "
            'Return ONLY valid JSON: {"derived_from": ["m_..."], "invalidates": ["m_..."]}.'
        )
        user_msg = f"Existing ACTIVE entries:\n{cand_lines}\n\nNEW entry:\n{new_text}"
        kwargs = {
            "model": self.slm_model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
        }
        try:
            resp = client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
        except Exception:
            resp = client.chat.completions.create(**kwargs)
        raw = (resp.choices[0].message.content or "").strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            return LinkDecision()
        try:
            return LinkDecision.model_validate_json(m.group(0))
        except Exception:
            return LinkDecision()

    def _cascade_supersede(self, target_idx: int, by_idx: int) -> None:
        """Marque `target_idx` comme superseded par `by_idx`, avec cap `max_hop` et anti-cycles."""
        queue: list[tuple[int, int]] = [(target_idx, 0)]
        visited: set[int] = set()
        while queue:
            cur, depth = queue.pop(0)
            if cur in visited or cur < 0 or cur >= len(self.nodes) or cur == by_idx or depth > self.max_hop:
                continue
            visited.add(cur)
            node = self.nodes[cur]
            node.status = "superseded"
            if by_idx not in node.superseded_by:
                node.superseded_by.append(by_idx)
            if depth < self.max_hop:
                for other in self.nodes:
                    if cur in other.derived_from and other.idx != by_idx and other.idx not in visited:
                        queue.append((other.idx, depth + 1))

    def add(self, doc_id: str, text: str) -> None:
        vec = self.embedder.encode([text], is_query=False)
        new_idx = len(self.nodes)
        opaque_id = self._make_opaque_id(new_idx, text)
        candidates: list[ProvenanceNode] = []

        if self.nodes and self._vectors is not None:
            scores = (self._vectors @ vec[0]).tolist()
            scored_active = [
                (scores[n.idx], n)
                for n in self.nodes
                if n.status == "active" and scores[n.idx] >= self.sim_threshold
            ]
            scored_active.sort(key=lambda x: -x[0])
            candidates = [n for _, n in scored_active[: self.max_candidates]]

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
            derived_from=derived,
        )
        self.nodes.append(node)
        self._vectors = vec if self._vectors is None else np.vstack([self._vectors, vec])

        for inv_idx in invalidated:
            self._cascade_supersede(inv_idx, new_idx)

    def dump(self) -> list[ItemMemoire]:
        return [
            ItemMemoire(
                doc_id=n.doc_id,
                text=f"[{n.status.upper()}] {n.text}" if n.status == "superseded" else n.text,
            )
            for n in self.nodes
        ]

    def search(self, query: str, top_k: int = 4) -> list[ItemMemoire]:
        if not self.nodes or self._vectors is None:
            return []
        q_vec = self.embedder.encode([query], is_query=True)[0]
        scores = (self._vectors @ q_vec).tolist()
        ranked = sorted(range(len(self.nodes)), key=lambda i: -scores[i])

        selected: list[tuple[int, float]] = []
        seen: set[int] = set()

        for idx in ranked:
            if len(selected) >= top_k:
                break
            node = self.nodes[idx]
            sc = float(scores[idx])
            if node.status == "active":
                if idx not in seen:
                    seen.add(idx)
                    selected.append((idx, sc))
            else:
                # Zombie-Pointer Redirection dans le budget strict top_k :
                # priorité au superseded_by le plus récent, puis au parent derived_from actif
                redirect_targets = list(reversed(node.superseded_by)) + [
                    p for p in node.derived_from if self.nodes[p].status == "active"
                ]
                for target_idx in redirect_targets:
                    if len(selected) >= top_k:
                        break
                    if 0 <= target_idx < len(self.nodes):
                        tnode = self.nodes[target_idx]
                        if tnode.status == "active" and target_idx not in seen:
                            seen.add(target_idx)
                            selected.append((target_idx, sc))

        return [
            ItemMemoire(doc_id=self.nodes[i].doc_id, text=self.nodes[i].text, score=round(sc, 4))
            for i, sc in selected[:top_k]
        ]
