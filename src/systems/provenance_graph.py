"""Parseur de Provenance & Dépendances Canoniques Inter-Langues (v0.5 — Phase 2 Dev Calibration).

Principes scientifiques (100 % générique, zéro fuite de taxonomie, zéro dépendance aux doc_id) :
1. Stockage immuable sans perte : jamais de traduction silencieuse ni de suppression destructive.
2. Prompt générique équilibré sur 3 relations agnostiques du domaine et des langues :
   - `derived_from` : dépendance/résumé d'une règle ou prémisse existante.
   - `invalidates` : invalidation complète (souvenir zombie -> masqué et redirigé).
   - `partially_updates` : affecté par un nouvel événement mais peut encore contenir des options
     de repli ou du contexte valide -> conservé avec balise `[UPDATED — CHECK NEWER EVENT]`
     ET accompagné de l'événement `superseded_by` dans le `top_k`.
3. IDs opaques aléatoires (`m_xxxxxx`) : aucune fuite d'ordre chronologique.
4. Garde-fou `max_hop=3` + anti-cycles (`visited`) + budget strict `<= top_k` dédupliqué.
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
    partially_updates: list[str] = Field(default_factory=list)


@dataclass
class ProvenanceNode:
    idx: int
    opaque_id: str  # ID opaque aléatoire (aucune fuite d'ordre chronologique)
    doc_id: str     # conservé uniquement pour l'audit, jamais lu par l'algorithme
    text: str
    status: str = "active"  # "active" | "partially_superseded" | "superseded"
    derived_from: list[int] = field(default_factory=list)
    superseded_by: list[int] = field(default_factory=list)


@dataclass
class ProvenanceGraphMemory:
    embedder: MultilingualEmbedder
    slm_model: str
    slm_base_url: str
    slm_api_key: str
    sim_threshold: float = 0.80
    max_candidates: int = 5
    max_hop: int = 3
    seed: int = 42
    dry_run: bool = False
    nodes: list[ProvenanceNode] = field(default_factory=list)
    _vectors: np.ndarray | None = None
    llm_write_calls: int = 0
    edges_derived: int = 0
    edges_invalidates: int = 0
    edges_partial: int = 0

    def reset(self) -> None:
        self.nodes = []
        self._vectors = None
        self.llm_write_calls = 0
        self.edges_derived = 0
        self.edges_invalidates = 0
        self.edges_partial = 0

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
        # Prompt 100 % générique, agnostique du domaine et des langues, zéro exemple tiré des tests
        sys_prompt = (
            "You maintain a multilingual provenance memory graph. "
            "Given a NEW entry and a list of existing ACTIVE entries with opaque IDs (e.g. m_1a2b3c), "
            "classify three directed relations regardless of language:\n"
            "1. 'derived_from': opaque IDs of existing entries that the NEW entry summarizes, applies, "
            "specializes, or depends on as a source rule or premise.\n"
            "2. 'invalidates': opaque IDs of existing entries whose entire statement, habit, or instruction "
            "is directly contradicted, replaced, or rendered completely obsolete by the NEW entry.\n"
            "3. 'partially_updates': opaque IDs of existing entries that are affected by the NEW entry "
            "(for example, one option or condition changed) while still containing valid fallback options, "
            "alternatives, or remaining valid context.\n"
            "Be conservative: only output an ID when the relation is clearly supported by the text. "
            "Do not put the same ID in both 'invalidates' and 'partially_updates'. "
            'Return ONLY valid JSON: {"derived_from": ["m_..."], "invalidates": ["m_..."], "partially_updates": ["m_..."]}.'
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

    def _mark_partial(self, target_idx: int, by_idx: int) -> None:
        """Marque `target_idx` comme partiellement mis à jour (reste lisible pour ses options de repli)."""
        if 0 <= target_idx < len(self.nodes) and target_idx != by_idx:
            node = self.nodes[target_idx]
            if node.status == "active":
                node.status = "partially_superseded"
            if by_idx not in node.superseded_by:
                node.superseded_by.append(by_idx)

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
                if n.status in ("active", "partially_superseded") and scores[n.idx] >= self.sim_threshold
            ]
            scored_active.sort(key=lambda x: -x[0])
            candidates = [n for _, n in scored_active[: self.max_candidates]]

        decision = self._classify_links(text, candidates) if candidates else LinkDecision()
        opaque_to_idx = {c.opaque_id: c.idx for c in candidates}
        derived = [opaque_to_idx[oid] for oid in decision.derived_from if oid in opaque_to_idx]
        partial = [opaque_to_idx[oid] for oid in decision.partially_updates if oid in opaque_to_idx]
        partial_set = set(partial)
        invalidated = [
            opaque_to_idx[oid]
            for oid in decision.invalidates
            if oid in opaque_to_idx and opaque_to_idx[oid] not in partial_set
        ]
        self.edges_derived += len(derived)
        self.edges_invalidates += len(invalidated)
        self.edges_partial += len(partial)

        node = ProvenanceNode(
            idx=new_idx,
            opaque_id=opaque_id,
            doc_id=doc_id,
            text=text,
            derived_from=derived,
        )
        self.nodes.append(node)
        self._vectors = vec if self._vectors is None else np.vstack([self._vectors, vec])

        for p_idx in partial:
            self._mark_partial(p_idx, new_idx)
        for inv_idx in invalidated:
            self._cascade_supersede(inv_idx, new_idx)

    def dump(self) -> list[ItemMemoire]:
        out: list[ItemMemoire] = []
        for n in self.nodes:
            if n.status == "superseded":
                txt = f"[SUPERSEDED] {n.text}"
            elif n.status == "partially_superseded":
                txt = f"[PARTIALLY_SUPERSEDED] {n.text}"
            else:
                txt = n.text
            out.append(ItemMemoire(doc_id=n.doc_id, text=txt))
        return out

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
            elif node.status == "partially_superseded":
                # Remonter d'abord l'événement de mise à jour le plus récent, puis conserver la règle mère
                for target_idx in reversed(node.superseded_by):
                    if len(selected) >= top_k:
                        break
                    if 0 <= target_idx < len(self.nodes):
                        tnode = self.nodes[target_idx]
                        if tnode.status == "active" and target_idx not in seen:
                            seen.add(target_idx)
                            selected.append((target_idx, sc))
                if len(selected) < top_k and idx not in seen:
                    seen.add(idx)
                    selected.append((idx, sc))
            else:
                # Zombie-Pointer Redirection dans le budget strict top_k :
                # priorité au superseded_by le plus récent, puis au parent derived_from lisible
                redirect_targets = list(reversed(node.superseded_by)) + [
                    p
                    for p in node.derived_from
                    if self.nodes[p].status in ("active", "partially_superseded")
                    or len(self.nodes[p].derived_from) == 0
                ]
                for target_idx in redirect_targets:
                    if len(selected) >= top_k:
                        break
                    if 0 <= target_idx < len(self.nodes):
                        tnode = self.nodes[target_idx]
                        can_read = (
                            tnode.status in ("active", "partially_superseded")
                            or len(tnode.derived_from) == 0
                        )
                        if can_read and target_idx not in seen:
                            seen.add(target_idx)
                            selected.append((target_idx, sc))
                # Topologie v0.6 : un nœud RACINE (derived_from == []) peut contenir une clause de repli ;
                # on le garde lisible avec balise [SUPERSEDED — CHECK NEWER EVENT] APRÈS avoir injecté superseded_by.
                # Un nœud DÉRIVÉ (derived_from != [], feuille zombie) n'est JAMAIS renvoyé.
                if len(node.derived_from) == 0 and len(selected) < top_k and idx not in seen:
                    seen.add(idx)
                    selected.append((idx, sc))

        out: list[ItemMemoire] = []
        for i, sc in selected[:top_k]:
            n = self.nodes[i]
            if n.status == "partially_superseded":
                txt = f"[UPDATED — CHECK NEWER EVENT] {n.text}"
            elif n.status == "superseded":
                txt = f"[SUPERSEDED — CHECK NEWER EVENT] {n.text}"
            else:
                txt = n.text
            out.append(ItemMemoire(doc_id=n.doc_id, text=txt, score=round(sc, 4)))
        return out
