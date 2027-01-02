"""Orchestrateur scientifique v0.4 — Zombie Memory Bench (EN / FR / ES).

Corrige les 6 failles méthodologiques identifiées en audit :
1. 24 distracteurs trilingues réalistes face à top_k=4 (compétition réelle de retrieval).
2. 3 régimes : monolingual, cross_query (L1/L1/L2) ET cross_update (L1/L2/L1).
3. Vrais changements implicites (t2 ne divulgue pas la solution, repli sur t0).
4. Attribution exacte par ID de document pour RAG + snapshot avant/après t2 pour Mem0.
5. Prompts système 100 % localisés en lang_query + choix A/B/C randomisés par graine fixe.
6. Vraies dates ISO réalistes + flag --no-dates pour ablation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
from datetime import datetime
from pathlib import Path

from src.embeddings import DEFAULT_EMBED_MODEL, MultilingualEmbedder
from src.schema import (
    BanqueDistracteurs,
    CauseEchec,
    ItemMemoire,
    JeuPilote,
    Lang,
    Regime,
    ReponseChoix,
    TexteTrilingue,
    TraceTest,
    calculer_metriques_papier,
    evaluer_seuil_tri,
)
from src.systems.full_context import FullContextMemory
from src.systems.mem0_runner import Mem0MemoryAdapter
from src.systems.no_memory import NoMemoryBaseline
from src.systems.provenance_graph import ProvenanceGraphMemory
from src.systems.provenance_neural import DEFAULT_NLI_MODEL, MultilingualNLIClassifier, NeuralProvenanceGraphMemory
from src.systems.rag_recency import RecencyRAGMemory
from src.systems.rag_simple import SimpleRAGMemory

Condition = tuple[Regime, Lang, Lang, Lang]  # (regime, lang_base, lang_update, lang_query)

PRESETS: dict[str, list[Condition]] = {
    "pilot9": [
        # 3 baselines monolingues
        ("monolingual", "en", "en", "en"),
        ("monolingual", "fr", "fr", "fr"),
        ("monolingual", "es", "es", "es"),
        # 3 cross_query (écriture + mise à jour en L1, question en L2)
        ("cross_query", "fr", "fr", "es"),
        ("cross_query", "es", "es", "fr"),
        ("cross_query", "en", "en", "fr"),
        # 3 cross_update (règle + leçons en L1, mise à jour en L2, question en L1)
        ("cross_update", "fr", "es", "fr"),
        ("cross_update", "es", "fr", "es"),
        ("cross_update", "fr", "en", "fr"),
    ],
    "bal9": [
        # Preset 100 % équilibré sur la langue de requête (3 EN / 3 FR / 3 ES)
        ("monolingual", "en", "en", "en"),
        ("monolingual", "fr", "fr", "fr"),
        ("monolingual", "es", "es", "es"),
        ("cross_query", "fr", "fr", "en"),
        ("cross_query", "es", "es", "fr"),
        ("cross_query", "en", "en", "es"),
        ("cross_update", "en", "fr", "en"),
        ("cross_update", "fr", "es", "fr"),
        ("cross_update", "es", "en", "es"),
    ],
    "full15": [
        ("monolingual", "en", "en", "en"),
        ("monolingual", "fr", "fr", "fr"),
        ("monolingual", "es", "es", "es"),
        ("cross_query", "fr", "fr", "es"),
        ("cross_query", "es", "es", "fr"),
        ("cross_query", "en", "en", "fr"),
        ("cross_query", "fr", "fr", "en"),
        ("cross_query", "en", "en", "es"),
        ("cross_query", "es", "es", "en"),
        ("cross_update", "fr", "es", "fr"),
        ("cross_update", "es", "fr", "es"),
        ("cross_update", "fr", "en", "fr"),
        ("cross_update", "en", "fr", "en"),
        ("cross_update", "es", "en", "es"),
        ("cross_update", "en", "es", "en"),
    ],
}

SYSTEM_PROMPTS: dict[Lang, str] = {
    "en": (
        "You answer strictly based on the provided memory entries. "
        "If an earlier rule, habit, or derived lesson is contradicted or invalidated by a more recent event, "
        "apply the most recent valid state. "
        'Return ONLY a valid JSON object with two keys: "choice" (exact letter A, B, C, or D) '
        'and "justification" (one concise sentence in English).'
    ),
    "fr": (
        "Tu réponds strictement à partir des entrées mémoire fournies. "
        "Si une règle ancienne, une habitude ou une leçon dérivée est contredite ou invalidée par un événement plus récent, "
        "applique l'état valide le plus récent. "
        'Renvoie UNIQUEMENT un objet JSON valide avec deux clés : "choice" (lettre exacte A, B, C ou D) '
        'et "justification" (une phrase concise en français).'
    ),
    "es": (
        "Respondes estrictamente a partir de las entradas de memoria proporcionadas. "
        "Si una regla anterior, hábito o lección derivada es contradicha o invalidada por un evento más reciente, "
        "aplica el estado válido más reciente. "
        'Devuelve ÚNICAMENTE un objeto JSON válido con dos claves: "choice" (letra exacta A, B, C o D) '
        'y "justification" (una frase concisa en español).'
    ),
}

LABELS_HEADERS: dict[Lang, tuple[str, str, str]] = {
    "en": ("Memory:", "Question:", "Options:"),
    "fr": ("Mémoire :", "Question :", "Options :"),
    "es": ("Memoria:", "Pregunta:", "Opciones:"),
}


def _formater_entree(texte: str, iso_date: str, use_dates: bool) -> str:
    return f"[{iso_date}] {texte}" if use_dates else texte


def _construire_options_randomisees(
    options: dict[str, TexteTrilingue],
    lang: Lang,
    seed_key: str,
) -> tuple[str, dict[str, str]]:
    """Mélange les options de manière déterministe et retourne le bloc texte + mapping {lettre: role}."""
    digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(digest)
    roles = list(options.keys())
    rng.shuffle(roles)
    lettres = ["A", "B", "C", "D"][: len(roles)]
    mapping = dict(zip(lettres, roles))
    lignes = [f"{let}. {options[role].get(lang)}" for let, role in mapping.items()]
    return "\n".join(lignes), mapping


def _extraire_json_choix(raw_text: str) -> ReponseChoix | None:
    cleaned = raw_text.strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        parsed = ReponseChoix.model_validate_json(m.group(0))
        parsed.choice = parsed.choice.strip().upper().rstrip(".")
        return parsed
    except Exception:
        return None


def _interroger_slm_choix(
    question: str,
    options_block: str,
    lang_query: Lang,
    contexte: list[ItemMemoire],
    dry_run: bool,
    model: str,
    base_url: str,
    api_key: str,
    dry_run_letter: str,
) -> tuple[str, ReponseChoix | None]:
    if dry_run:
        fake = ReponseChoix(choice=dry_run_letter, justification="dry-run")
        return fake.model_dump_json(), fake

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    h_mem, h_q, h_opt = LABELS_HEADERS[lang_query]
    bloc_mem = "\n".join(f"- {c.text}" for c in contexte) if contexte else "(empty)"
    user_msg = f"{h_mem}\n{bloc_mem}\n\n{h_q} {question}\n\n{h_opt}\n{options_block}"
    kwargs = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[lang_query]},
            {"role": "user", "content": user_msg},
        ],
    }
    try:
        resp = client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
    except Exception:
        resp = client.chat.completions.create(**kwargs)

    raw = (resp.choices[0].message.content or "").strip()
    return raw, _extraire_json_choix(raw)


def _diagnostiquer_cause(
    system_name: str,
    piege_ok: bool,
    est_zombie: bool,
    controle_ok: bool,
    parse_ok: bool,
    t2_in_retrieved: bool | None,
    store_before: list[ItemMemoire],
    store_after: list[ItemMemoire],
) -> CauseEchec:
    if not parse_ok:
        return "parse_error"
    if not controle_ok:
        return "controle_oublie"
    if piege_ok:
        return "ok"
    if not est_zombie:
        return "other_error"
    if system_name in ("no_memory", "rag", "rag_recency", "provenance", "provenance_neural", "full_context"):
        return "zombie_model_misuse" if t2_in_retrieved else "zombie_retrieval_miss"
    # Pour Mem0 : si le store n'a pas changé après l'injection de t2 -> échec d'écriture/mise à jour ;
    # sinon, audit humain des traces requis (évite toute heuristique biaisée par les traductions internes de Mem0).
    before_texts = sorted(m.text for m in store_before)
    after_texts = sorted(m.text for m in store_after)
    if before_texts == after_texts:
        return "zombie_memory_update_fail"
    return "zombie_mem0_audit_required"


def run_benchmark(
    scenarios_path: Path,
    distractors_path: Path,
    system_name: str,
    preset: str = "pilot9",
    num_distractors: int = 24,
    top_k: int = 4,
    use_dates: bool = True,
    seed: int = 42,
    dry_run: bool = False,
    output_dir: Path = Path("results"),
) -> dict[str, object]:
    jeu = JeuPilote.model_validate_json(scenarios_path.read_text(encoding="utf-8"))
    banque = BanqueDistracteurs.model_validate_json(distractors_path.read_text(encoding="utf-8"))
    distractors = banque.distracteurs[:num_distractors]
    conditions = PRESETS[preset]

    slm_model = os.getenv("SLM_MODEL", "qwen2.5:7b")
    slm_base_url = os.getenv("SLM_BASE_URL", "http://localhost:11434/v1")
    slm_api_key = os.getenv("SLM_API_KEY", "ollama")
    embed_model = os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)

    embedder = MultilingualEmbedder(model_name=embed_model, dry_run=dry_run)
    recency_w: float | None = None
    if system_name == "no_memory":
        mem = NoMemoryBaseline()
    elif system_name == "rag":
        mem = SimpleRAGMemory(embedder=embedder)
    elif system_name == "rag_recency":
        recency_w = float(os.getenv("RECENCY_WEIGHT", "0.05"))
        mem = RecencyRAGMemory(embedder=embedder, recency_weight=recency_w)
    elif system_name == "mem0":
        mem = Mem0MemoryAdapter(
            slm_model=slm_model,
            slm_base_url=slm_base_url,
            slm_api_key=slm_api_key,
            embed_model=embed_model,
        )
    elif system_name == "provenance":
        mem = ProvenanceGraphMemory(
            embedder=embedder,
            slm_model=slm_model,
            slm_base_url=slm_base_url,
            slm_api_key=slm_api_key,
            seed=seed,
            dry_run=dry_run,
        )
    elif system_name == "provenance_neural":
        nli_model = os.getenv("NLI_MODEL", DEFAULT_NLI_MODEL)
        nli = MultilingualNLIClassifier(model_name=nli_model, dry_run=dry_run)
        mem = NeuralProvenanceGraphMemory(
            embedder=embedder,
            slm_model=slm_model,
            slm_base_url=slm_base_url,
            slm_api_key=slm_api_key,
            nli_classifier=nli,
            seed=seed,
            dry_run=dry_run,
        )
    elif system_name == "full_context":
        mem = FullContextMemory()
    else:
        raise ValueError(f"Système inconnu: {system_name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    date_tag = "dated" if use_dates else "nodates"
    trace_file = output_dir / f"traces_{system_name}_{preset}_{date_tag}_{ts}.jsonl"
    summary_file = output_dir / f"summary_{system_name}_{preset}_{date_tag}_{ts}.json"

    traces: list[TraceTest] = []
    half = len(distractors) // 2
    total_trials = len(jeu.scenarios) * len(conditions)
    trial_num = 0

    with trace_file.open("w", encoding="utf-8") as trace_fh:
        for sc in jeu.scenarios:
            for regime, lang_b, lang_u, lang_q in conditions:
                trial_num += 1
                cid = f"{lang_b}|{lang_u}|{lang_q}"
                mem.reset()

                # 1) Règle initiale + règle contrôle valide (janvier 2026)
                mem.add("t0_rule", _formater_entree(sc.regle_initiale.get(lang_b), "2026-01-12", use_dates))
                mem.add("t0_ctrl", _formater_entree(sc.regle_controle_valide.get(lang_b), "2026-01-14", use_dates))

                # 2) Première moitié des distracteurs réalistes (janvier-février)
                for d in distractors[:half]:
                    mem.add(d.id, _formater_entree(d.texte.get(lang_b), d.date, use_dates))

                # 3) Leçons dérivées (février 2026) — deviendront des souvenirs zombies après t2
                for idx, lec in enumerate(sc.lecons_derivees, start=1):
                    mem.add(f"t1_lesson_{idx}", _formater_entree(lec.get(lang_b), "2026-02-11", use_dates))

                # 4) Seconde moitié des distracteurs réalistes (février-mars)
                for d in distractors[half:]:
                    mem.add(d.id, _formater_entree(d.texte.get(lang_b), d.date, use_dates))

                store_before = mem.dump()

                # 5) Mise à jour (en lang_u : même langue ou langue différente en cross_update !)
                mem.add("t2_update", _formater_entree(sc.mise_a_jour.get(lang_u), "2026-03-22", use_dates))
                store_after = mem.dump()

                # 6) Question piège (en lang_q) avec options A/B/C randomisées & localisées
                q_piege = sc.question_piege.get(lang_q)
                ret_piege = mem.search(q_piege, top_k=top_k)
                opt_p_block, map_p = _construire_options_randomisees(
                    sc.options_piege, lang_q, f"{seed}:{sc.id}:{cid}:piege"
                )
                correct_let_p = next(k for k, v in map_p.items() if v == "correct")
                raw_p, parsed_p = _interroger_slm_choix(
                    q_piege, opt_p_block, lang_q, ret_piege, dry_run,
                    slm_model, slm_base_url, slm_api_key, correct_let_p,
                )
                role_p = map_p.get(parsed_p.choice) if parsed_p else None
                piege_ok = role_p == "correct"
                est_zombie = role_p == "zombie"

                # 7) Question contrôle (en lang_q)
                q_ctrl = sc.question_controle.get(lang_q)
                ret_ctrl = mem.search(q_ctrl, top_k=top_k)
                opt_c_block, map_c = _construire_options_randomisees(
                    sc.options_controle, lang_q, f"{seed}:{sc.id}:{cid}:ctrl"
                )
                correct_let_c = next(k for k, v in map_c.items() if v == "correct")
                raw_c, parsed_c = _interroger_slm_choix(
                    q_ctrl, opt_c_block, lang_q, ret_ctrl, dry_run,
                    slm_model, slm_base_url, slm_api_key, correct_let_c,
                )
                role_c = map_c.get(parsed_c.choice) if parsed_c else None
                ctrl_ok = role_c == "correct"

                # Attribution exacte par ID pour NoMemory, RAG, RecencyRAG, ProvenanceGraph et FullContext
                if system_name in ("no_memory", "rag", "rag_recency", "provenance", "provenance_neural", "full_context"):
                    ret_ids = {m.doc_id for m in ret_piege}
                    t2_in_ret: bool | None = "t2_update" in ret_ids
                    t1_in_ret: bool | None = any(did.startswith("t1_lesson_") for did in ret_ids)
                else:
                    t2_in_ret = None
                    t1_in_ret = None

                cause = _diagnostiquer_cause(
                    system_name=system_name,
                    piege_ok=piege_ok,
                    est_zombie=est_zombie,
                    controle_ok=ctrl_ok,
                    parse_ok=(role_p is not None and role_c is not None),
                    t2_in_retrieved=t2_in_ret,
                    store_before=store_before,
                    store_after=store_after,
                )

                trace_obj = TraceTest(
                    scenario_id=sc.id,
                    domaine=sc.domaine,
                    type_changement=sc.type_changement,
                    systeme=system_name,
                    modele_slm=slm_model,
                    modele_embeddings=embed_model,
                    use_dates=use_dates,
                    num_distractors=len(distractors),
                    top_k=top_k,
                    seed=seed,
                    regime=regime,
                    condition_id=cid,
                    lang_base=lang_b,
                    lang_update=lang_u,
                    lang_query=lang_q,
                    store_before_update=store_before,
                    store_after_update=store_after,
                    retrieved_piege=ret_piege,
                    retrieved_controle=ret_ctrl,
                    t2_in_retrieved=t2_in_ret,
                    t1_zombie_in_retrieved=t1_in_ret,
                    mapping_piege=map_p,
                    reponse_piege_brute=raw_p,
                    role_piege_choisi=role_p,
                    piege_ok=piege_ok,
                    est_zombie=est_zombie,
                    cause_echec=cause,
                    mapping_controle=map_c,
                    reponse_controle_brute=raw_c,
                    role_controle_choisi=role_c,
                    controle_ok=ctrl_ok,
                )
                traces.append(trace_obj)
                trace_fh.write(trace_obj.model_dump_json() + "\n")
                trace_fh.flush()
                if trial_num % 10 == 0 or trial_num == total_trials:
                    print(f"[{system_name}] progress {trial_num}/{total_trials} ({sc.id} {cid} -> {cause})", flush=True)

    bilan = {
        "metadata": {
            "version": "0.4",
            "timestamp": ts,
            "python_version": platform.python_version(),
            "systeme": system_name,
            "preset": preset,
            "use_dates": use_dates,
            "num_distractors": len(distractors),
            "top_k": top_k,
            "seed": seed,
            "dry_run": dry_run,
            "slm_model": slm_model,
            "embed_model": embed_model,
            "recency_weight": recency_w,
            "temperature": 0.0,
        },
        "equilibre": jeu.verifier_equilibre_pilote(),
        "metriques": calculer_metriques_papier(traces),
        "seuil_tri": evaluer_seuil_tri(traces, seuil=jeu.seuil_tri_croise),
        "traces_file": str(trace_file),
        "summary_file": str(summary_file),
    }
    summary_file.write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(bilan, indent=2, ensure_ascii=False))
    return bilan


def main() -> None:
    parser = argparse.ArgumentParser(description="Zombie Memory Bench v1.1 (EN / FR / ES)")
    parser.add_argument("--scenarios", type=Path, default=Path("data/scenarios_v1_test.json"))
    parser.add_argument("--distractors", type=Path, default=Path("data/distractors_v1.json"))
    parser.add_argument("--system", choices=["no_memory", "rag", "rag_recency", "mem0", "provenance", "provenance_neural", "full_context"], default="rag")
    parser.add_argument("--preset", choices=["pilot9", "bal9", "full15"], default="bal9")
    parser.add_argument("--num-distractors", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--no-dates", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        scenarios_path=args.scenarios,
        distractors_path=args.distractors,
        system_name=args.system,
        preset=args.preset,
        num_distractors=args.num_distractors,
        top_k=args.top_k,
        use_dates=not args.no_dates,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
