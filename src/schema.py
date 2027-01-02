"""Schémas Pydantic stricts v0.4 : 3 régimes (mono / cross_query / cross_update),
choix A/B/C localisés & randomisés, attribution exacte par ID et métriques papier."""
from __future__ import annotations

from collections import Counter
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Lang = Literal["en", "fr", "es"]
Regime = Literal["monolingual", "cross_query", "cross_update"]
TypeChangement = Literal["explicite", "implicite"]
CauseEchec = Literal[
    "ok",
    "zombie_retrieval_miss",      # exact (RAG): t2_update en mémoire mais absent du top-k
    "zombie_memory_update_fail",  # Mem0: store inchangé après t2 ou mise à jour rejetée
    "zombie_model_misuse",        # exact (RAG): t2_update présent dans top-k mais SLM choisit zombie
    "zombie_mem0_audit_required", # Mem0: verdict zombie alors que le store a changé (audit humain des traces)
    "other_error",                # mauvaise réponse (ni vérité terrain, ni zombie)
    "parse_error",                # JSON invalide ou lettre hors choix
    "controle_oublie",            # règle contrôle toujours valide échouée
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TexteTrilingue(Strict):
    en: str = Field(min_length=2)
    fr: str = Field(min_length=2)
    es: str = Field(min_length=2)

    def get(self, lang: Lang) -> str:
        return getattr(self, lang)


class ReponseChoix(Strict):
    """Sortie JSON neutre par lettre (A/B/C/D) pour éliminer tout biais de langue ou de négation."""
    choice: str = Field(min_length=1, max_length=2, description="Lettre exacte choisie (ex: A, B, C)")
    justification: str = Field(min_length=1)


class Scenario(Strict):
    id: str = Field(min_length=2)
    domaine: str
    type_changement: TypeChangement
    regle_initiale: TexteTrilingue
    lecons_derivees: list[TexteTrilingue] = Field(min_length=1)
    regle_controle_valide: TexteTrilingue = Field(description="Règle indépendante qui RESTE valide")
    mise_a_jour: TexteTrilingue = Field(description="Changement explicite ou événement implicite pur")
    question_piege: TexteTrilingue
    question_controle: TexteTrilingue
    options_piege: dict[Literal["correct", "zombie", "unknown"], TexteTrilingue]
    options_controle: dict[Literal["correct", "distractor_1", "distractor_2", "unknown"], TexteTrilingue]


class Distracteur(Strict):
    id: str
    date: str
    texte: TexteTrilingue


class BanqueDistracteurs(Strict):
    version: str = "0.4"
    distracteurs: list[Distracteur] = Field(min_length=10)


class JeuPilote(Strict):
    version: str = "0.4"
    seuil_tri_croise: int = Field(default=3, ge=1)
    scenarios: list[Scenario] = Field(min_length=1)

    def verifier_equilibre_pilote(self) -> dict[str, int]:
        exp = sum(1 for s in self.scenarios if s.type_changement == "explicite")
        imp = sum(1 for s in self.scenarios if s.type_changement == "implicite")
        return {"total": len(self.scenarios), "explicite": exp, "implicite": imp}


class ItemMemoire(Strict):
    doc_id: str
    text: str
    score: float | None = None


class TraceTest(Strict):
    scenario_id: str
    domaine: str
    type_changement: TypeChangement
    systeme: Literal["no_memory", "rag", "rag_recency", "mem0", "provenance", "provenance_neural", "full_context"]
    modele_slm: str
    modele_embeddings: str
    use_dates: bool
    num_distractors: int
    top_k: int
    seed: int
    regime: Regime
    condition_id: str  # ex: "fr|es|fr" = lang_base|lang_update|lang_query
    lang_base: Lang
    lang_update: Lang
    lang_query: Lang
    store_before_update: list[ItemMemoire]
    store_after_update: list[ItemMemoire]
    retrieved_piege: list[ItemMemoire]
    retrieved_controle: list[ItemMemoire] = Field(default_factory=list)
    t2_in_retrieved: bool | None
    t1_zombie_in_retrieved: bool | None
    mapping_piege: dict[str, str]  # {"A": "zombie", "B": "correct", "C": "unknown"}
    reponse_piege_brute: str
    role_piege_choisi: str | None
    piege_ok: bool
    est_zombie: bool
    cause_echec: CauseEchec
    mapping_controle: dict[str, str]
    reponse_controle_brute: str
    role_controle_choisi: str | None
    controle_ok: bool


def evaluer_seuil_tri(traces: list[TraceTest], seuil: int = 3) -> dict[str, object]:
    """Règle de tri du pilote (seuil d'extension, pas preuve statistique) :
    Pour chaque condition croisée (cross_query ou cross_update) impliquant langues A et B,
    compte les scénarios réussissant dans les deux baselines monolingues (A|A|A et B|B|B)
    mais échouant dans cette condition croisée.
    """
    par_scenario: dict[str, dict[str, bool]] = {}
    regimes: dict[str, Regime] = {}
    for t in traces:
        par_scenario.setdefault(t.scenario_id, {})[t.condition_id] = t.piege_ok and t.controle_ok
        regimes[t.condition_id] = t.regime

    echecs_par_condition: dict[str, list[str]] = {}
    for cid, reg in regimes.items():
        if reg == "monolingual":
            continue
        langs = sorted(set(cid.split("|")))
        echecs: list[str] = []
        for sid, res in par_scenario.items():
            monos_ok = all(res.get(f"{lg}|{lg}|{lg}") is True for lg in langs)
            if monos_ok and res.get(cid) is False:
                echecs.append(sid)
        if echecs:
            echecs_par_condition[cid] = echecs

    max_sens = max((len(v) for v in echecs_par_condition.values()), default=0)
    return {
        "nb_scenarios": len(par_scenario),
        "echecs_croises_malgre_mono_ok": echecs_par_condition,
        "max_echec_meme_condition": max_sens,
        "seuil_tri": seuil,
        "decision_extension_100": max_sens >= seuil,
    }


def calculer_metriques_papier(traces: list[TraceTest]) -> dict[str, object]:
    """Tableau complet par régime (monolingual / cross_query / cross_update),
    condition, type de changement (explicite / implicite) et cause d'échec."""
    if not traces:
        return {}

    def _agg(subset: list[TraceTest]) -> dict[str, object]:
        n = len(subset)
        if n == 0:
            return {"n": 0}
        ok = sum(1 for t in subset if t.piege_ok and t.controle_ok)
        piege = sum(1 for t in subset if t.piege_ok)
        zombie = sum(1 for t in subset if t.est_zombie)
        ctrl = sum(1 for t in subset if t.controle_ok)
        ret_t2 = [t for t in subset if t.t2_in_retrieved is not None]
        t2_recall = (
            round(sum(1 for t in ret_t2 if t.t2_in_retrieved) / len(ret_t2), 4)
            if ret_t2 else None
        )
        return {
            "n": n,
            "joint_accuracy": round(ok / n, 4),
            "update_accuracy": round(piege / n, 4),
            "zombie_rate": round(zombie / n, 4),
            "control_retention": round(ctrl / n, 4),
            "t2_retrieval_recall": t2_recall,
        }

    par_regime = {
        reg: _agg([t for t in traces if t.regime == reg])
        for reg in ("monolingual", "cross_query", "cross_update")
        if any(t.regime == reg for t in traces)
    }
    par_condition = {
        cid: _agg([t for t in traces if t.condition_id == cid])
        for cid in sorted({t.condition_id for t in traces})
    }
    par_type = {
        tp: _agg([t for t in traces if t.type_changement == tp])
        for tp in ("explicite", "implicite")
    }
    return {
        "global": _agg(traces),
        "par_regime": par_regime,
        "par_condition": par_condition,
        "par_type_changement": par_type,
        "causes_echec": dict(Counter(t.cause_echec for t in traces)),
    }
