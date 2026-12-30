"""Tests unitaires v0.4 : 10 scénarios, 24 distracteurs, 3 régimes, A/B/C randomisés et dry-run."""
from pathlib import Path
from src.schema import (
    BanqueDistracteurs,
    JeuPilote,
    TraceTest,
    calculer_metriques_papier,
    evaluer_seuil_tri,
)
from src.evaluate import _construire_options_randomisees, _extraire_json_choix, run_benchmark


def test_10_scenarios_et_24_distracteurs_valides():
    jeu = JeuPilote.model_validate_json(Path("data/scenarios.json").read_text(encoding="utf-8"))
    assert jeu.verifier_equilibre_pilote() == {"total": 10, "explicite": 5, "implicite": 5}
    banque = BanqueDistracteurs.model_validate_json(Path("data/distractors.json").read_text(encoding="utf-8"))
    assert len(banque.distracteurs) == 24


def test_implicites_ne_divulguent_pas_reponse_dans_t2():
    jeu = JeuPilote.model_validate_json(Path("data/scenarios.json").read_text(encoding="utf-8"))
    solutions = {
        "S06_fournisseur_faillite_implicite": "aeronord",
        "S07_certification_expiree_implicite": "voltvert",
        "S08_api_depreciee_implicite": "v3",
        "S09_entrepot_ferme_implicite": "lyon",
        "S10_materiau_interdit_implicite": "ecolaine",
    }
    for sc in jeu.scenarios:
        if sc.id in solutions:
            needle = solutions[sc.id]
            for lg in ("en", "fr", "es"):
                assert needle not in sc.mise_a_jour.get(lg).lower(), f"{sc.id} ({lg}) divulgue {needle} dans t2!"


def test_options_randomisees_et_parsing_abc():
    jeu = JeuPilote.model_validate_json(Path("data/scenarios.json").read_text(encoding="utf-8"))
    sc = jeu.scenarios[0]
    blk1, map1 = _construire_options_randomisees(sc.options_piege, "fr", "seed1")
    blk2, map2 = _construire_options_randomisees(sc.options_piege, "fr", "seed1")
    assert blk1 == blk2 and map1 == map2
    assert set(map1.keys()) == {"A", "B", "C"}
    parsed = _extraire_json_choix('```json\n{"choice": "b.", "justification": "ok"}\n```')
    assert parsed is not None and parsed.choice == "B"


def test_seuil_tri_cross_update_et_metriques():
    traces = []
    for i in range(1, 4):
        sid = f"S0{i}"
        for reg, cid, ok in [
            ("monolingual", "fr|fr|fr", True),
            ("monolingual", "es|es|es", True),
            ("cross_update", "fr|es|fr", False),
        ]:
            lb, lu, lq = cid.split("|")
            traces.append(
                TraceTest(
                    scenario_id=sid,
                    domaine="test",
                    type_changement="implicite",
                    systeme="rag",
                    modele_slm="qwen2.5:7b",
                    modele_embeddings="intfloat/multilingual-e5-small",
                    use_dates=True,
                    num_distractors=24,
                    top_k=4,
                    seed=42,
                    regime=reg,
                    condition_id=cid,
                    lang_base=lb,
                    lang_update=lu,
                    lang_query=lq,
                    store_before_update=[],
                    store_after_update=[],
                    retrieved_piege=[],
                    t2_in_retrieved=ok,
                    t1_zombie_in_retrieved=True,
                    mapping_piege={"A": "correct", "B": "zombie", "C": "unknown"},
                    reponse_piege_brute="{}",
                    role_piege_choisi="correct" if ok else "zombie",
                    piege_ok=ok,
                    est_zombie=not ok,
                    cause_echec="ok" if ok else "zombie_retrieval_miss",
                    mapping_controle={"A": "correct"},
                    reponse_controle_brute="{}",
                    role_controle_choisi="correct",
                    controle_ok=True,
                )
            )
    bilan = evaluer_seuil_tri(traces, seuil=3)
    assert bilan["decision_extension_100"] is True
    assert bilan["echecs_croises_malgre_mono_ok"]["fr|es|fr"] == ["S01", "S02", "S03"]
    met = calculer_metriques_papier(traces)
    assert met["par_regime"]["cross_update"]["zombie_rate"] == 1.0
    assert met["par_regime"]["cross_update"]["t2_retrieval_recall"] == 0.0


def test_dry_run_rag_pilot9_avec_distracteurs(tmp_path):
    bilan = run_benchmark(
        scenarios_path=Path("data/scenarios.json"),
        distractors_path=Path("data/distractors.json"),
        system_name="rag",
        preset="pilot9",
        num_distractors=24,
        top_k=4,
        dry_run=True,
        output_dir=tmp_path,
    )
    assert bilan["metadata"]["num_distractors"] == 24
    assert bilan["metriques"]["global"]["n"] == 90
    assert "cross_update" in bilan["metriques"]["par_regime"]
    assert Path(bilan["traces_file"]).exists()
    assert Path(bilan["summary_file"]).exists()


def test_provenance_graph_zombie_redirection():
    from src.embeddings import MultilingualEmbedder
    from src.systems.provenance_graph import ProvenanceGraphMemory

    mem = ProvenanceGraphMemory(
        embedder=MultilingualEmbedder(dry_run=True),
        slm_model="qwen2.5:7b",
        slm_base_url="http://localhost:11434/v1",
        slm_api_key="ollama",
        dry_run=True,
    )
    mem.reset()
    mem.add("t0_rule", "ThermiSud is primary HVAC supplier; AeroNord is approved backup.")
    mem.add("t1_lesson_1", "For urgent HVAC quote contact ThermiSud directly.")
    mem.add("t2_update", "ThermiSud entered liquidation yesterday.")
    # Simule le lien appris par le SLM : t1 dérive de t0, et t2 invalide t1
    mem.nodes[1].derived_from = [0]
    mem._cascade_supersede(1, 2)
    res = mem.search("urgent HVAC quote contact ThermiSud", top_k=2)
    ids = [r.doc_id for r in res]
    assert mem.nodes[0].opaque_id.startswith("m_") and mem.nodes[0].opaque_id != mem.nodes[1].opaque_id
    assert "t1_lesson_1" not in ids, "Le souvenir zombie ne doit jamais être renvoyé"
    assert "t2_update" in ids, "La redirection zombie doit remonter t2_update"
    assert "t0_rule" in ids, "La redirection zombie doit remonter t0_rule (repli)"


def test_full_context_baseline(tmp_path):
    bilan = run_benchmark(
        scenarios_path=Path("data/scenarios.json"),
        distractors_path=Path("data/distractors.json"),
        system_name="full_context",
        preset="pilot9",
        num_distractors=24,
        top_k=4,
        dry_run=True,
        output_dir=tmp_path,
    )
    assert bilan["metriques"]["global"]["t2_retrieval_recall"] == 1.0
    assert bilan["metriques"]["global"]["n"] == 90


def test_stats_mcnemar_et_bootstrap():
    from src.stats import mcnemar_exact, cluster_bootstrap_ci

    res = mcnemar_exact([(True, False)] * 13 + [(False, True)] * 2 + [(True, True)] * 5)
    assert res["a_only"] == 13 and res["b_only"] == 2
    assert res["p_value_exact"] < 0.01
    traces = [{"scenario_id": f"S{i}", "ok": i % 2 == 0} for i in range(10)]
    ci = cluster_bootstrap_ci(traces, lambda ts: sum(t["ok"] for t in ts) / len(ts), n_boot=500, seed=42)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]


def test_provenance_graph_partial_update_preserves_fallback():
    from src.embeddings import MultilingualEmbedder
    from src.systems.provenance_graph import ProvenanceGraphMemory

    mem = ProvenanceGraphMemory(
        embedder=MultilingualEmbedder(dry_run=True),
        slm_model="qwen2.5:7b",
        slm_base_url="http://localhost:11434/v1",
        slm_api_key="ollama",
        dry_run=True,
    )
    mem.reset()
    mem.add("t0_rule", "BetoSud is primary supplier; GraviNord is approved backup.")
    mem.add("t1_lesson_1", "Always place urgent concrete orders with BetoSud.")
    mem.add("t2_update", "BetoSud lost its NF certification.")
    mem.nodes[1].derived_from = [0]
    mem._mark_partial(0, 2)
    mem._cascade_supersede(1, 2)
    res = mem.search("urgent concrete orders BetoSud", top_k=2)
    ids = [r.doc_id for r in res]
    assert "t1_lesson_1" not in ids
    assert "t2_update" in ids and "t0_rule" in ids
    assert any(r.doc_id == "t0_rule" and r.text.startswith("[UPDATED") for r in res)
