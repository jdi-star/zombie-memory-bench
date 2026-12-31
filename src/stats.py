"""Statistiques scientifiques pour Zombie Memory Bench (Phase 2 — niveau ACL/EMNLP).

Implémente (sans dépendances externes lourdes) :
1. Test de McNemar exact (binomial bilatéral) apparié par (scenario_id, condition_id).
2. Intervalles de confiance bootstrap 95 % CLUSTERISÉS par scénario (unité d'inférence = scénario).
3. Matrice de confusion détaillée : correct / zombie / abstention (unknown) / contrôle oublié.

Usage CLI :
    python -m src.stats results/traces_rag.jsonl results/traces_provenance.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def _load_traces(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mcnemar_exact(pairs: list[tuple[bool, bool]]) -> dict[str, float | int]:
    """Test de McNemar exact (binomial bilatéral) sur paires (ok_A, ok_B).

    b = A réussi, B échoue ; c = A échoue, B réussi.
    """
    both_ok = sum(1 for a, b in pairs if a and b)
    both_fail = sum(1 for a, b in pairs if not a and not b)
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if not a and b)
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        # Somme binomiale exacte P(X <= k) pour X ~ Bin(n_disc, 0.5), puis ×2 bilatéral
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(pairs),
        "both_ok": both_ok,
        "a_only": a_only,
        "b_only": b_only,
        "both_fail": both_fail,
        "delta_b_minus_a": round((b_only - a_only) / len(pairs), 4) if pairs else 0.0,
        "p_value_exact": round(p_val, 6),
    }


def cluster_bootstrap_ci(
    traces: list[dict],
    metric_fn,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """IC bootstrap (1-alpha) clusterisé par `scenario_id` (ré-échantillonnage des scénarios)."""
    by_scenario: dict[str, list[dict]] = {}
    for t in traces:
        by_scenario.setdefault(t["scenario_id"], []).append(t)
    sids = sorted(by_scenario.keys())
    if not sids:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    point = float(metric_fn(traces))
    rng = random.Random(seed)
    samples: list[float] = []
    n_s = len(sids)
    for _ in range(n_boot):
        chosen = [rng.choice(sids) for _ in range(n_s)]
        boot_traces = [t for sid in chosen for t in by_scenario[sid]]
        samples.append(float(metric_fn(boot_traces)))
    samples.sort()
    lo_idx = int((alpha / 2.0) * n_boot)
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "point": round(point, 4),
        "ci_low": round(samples[lo_idx], 4),
        "ci_high": round(samples[hi_idx], 4),
    }


def summarize_with_ci(traces: list[dict], n_boot: int = 2000, seed: int = 42) -> dict[str, object]:
    def _joint(ts: list[dict]) -> float:
        return sum(1 for t in ts if t["piege_ok"] and t["controle_ok"]) / len(ts)

    def _zombie(ts: list[dict]) -> float:
        return sum(1 for t in ts if t["est_zombie"]) / len(ts)

    def _ctrl(ts: list[dict]) -> float:
        return sum(1 for t in ts if t["controle_ok"]) / len(ts)

    def _unknown(ts: list[dict]) -> float:
        return sum(1 for t in ts if t.get("role_piege_choisi") == "unknown") / len(ts)

    return {
        "n_trials": len(traces),
        "n_scenarios": len({t["scenario_id"] for t in traces}),
        "joint_accuracy_ci95": cluster_bootstrap_ci(traces, _joint, n_boot=n_boot, seed=seed),
        "zombie_rate_ci95": cluster_bootstrap_ci(traces, _zombie, n_boot=n_boot, seed=seed),
        "control_retention_ci95": cluster_bootstrap_ci(traces, _ctrl, n_boot=n_boot, seed=seed),
        "abstention_unknown_ci95": cluster_bootstrap_ci(traces, _unknown, n_boot=n_boot, seed=seed),
    }


def scenario_permutation_test(
    ta: list[dict],
    tb: list[dict],
    metric_fn,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Test de permutation apparié AU NIVEAU SCÉNARIO (zéro pseudo-réplication).

    Calcule le score de chaque scénario (moyenne sur ses 9 conditions) pour A et B,
    puis effectue `n_perm` permutations de signe sur les différences appariées par scénario.
    """
    by_a: dict[str, list[dict]] = {}
    by_b: dict[str, list[dict]] = {}
    for t in ta:
        by_a.setdefault(t["scenario_id"], []).append(t)
    for t in tb:
        by_b.setdefault(t["scenario_id"], []).append(t)
    sids = sorted(set(by_a.keys()) & set(by_b.keys()))
    diffs = [float(metric_fn(by_b[s])) - float(metric_fn(by_a[s])) for s in sids]
    n_s = len(diffs)
    if n_s == 0:
        return {"n_scenarios": 0, "mean_diff_b_minus_a": 0.0, "p_value_perm_scenario": 1.0}
    obs = sum(diffs) / n_s
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s_val = sum((d if rng.random() < 0.5 else -d) for d in diffs) / n_s
        if abs(s_val) >= abs(obs) - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_perm + 1)
    b_better = sum(1 for d in diffs if d > 1e-9)
    a_better = sum(1 for d in diffs if d < -1e-9)
    ties = n_s - b_better - a_better
    return {
        "n_scenarios": n_s,
        "scenarios_b_better": b_better,
        "scenarios_a_better": a_better,
        "scenarios_tied": ties,
        "mean_diff_b_minus_a": round(obs, 4),
        "p_value_perm_scenario": round(p_val, 6),
    }


def compare_two_runs(path_a: Path, path_b: Path, n_boot: int = 2000, seed: int = 42) -> dict[str, object]:
    ta = _load_traces(path_a)
    tb = _load_traces(path_b)
    idx_a = {(t["scenario_id"], t["condition_id"]): t for t in ta}
    idx_b = {(t["scenario_id"], t["condition_id"]): t for t in tb}
    common = sorted(set(idx_a.keys()) & set(idx_b.keys()))

    joint_pairs = [
        (bool(idx_a[k]["piege_ok"] and idx_a[k]["controle_ok"]), bool(idx_b[k]["piege_ok"] and idx_b[k]["controle_ok"]))
        for k in common
    ]
    zombie_pairs = [
        (bool(idx_a[k]["est_zombie"]), bool(idx_b[k]["est_zombie"]))
        for k in common
    ]
    _joint_fn = lambda ts: sum(1 for t in ts if t["piege_ok"] and t["controle_ok"]) / len(ts)
    _zombie_fn = lambda ts: sum(1 for t in ts if t["est_zombie"]) / len(ts)
    return {
        "system_a": ta[0]["systeme"] if ta else "unknown",
        "system_b": tb[0]["systeme"] if tb else "unknown",
        "summary_a": summarize_with_ci(ta, n_boot=n_boot, seed=seed),
        "summary_b": summarize_with_ci(tb, n_boot=n_boot, seed=seed),
        "scenario_perm_joint_accuracy": scenario_permutation_test(ta, tb, _joint_fn, seed=seed),
        "scenario_perm_zombie_rate": scenario_permutation_test(ta, tb, _zombie_fn, seed=seed),
        "mcnemar_joint_accuracy_trial_level": mcnemar_exact(joint_pairs),
        "mcnemar_zombie_rate_trial_level": mcnemar_exact(zombie_pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistiques McNemar + IC bootstrap 95 % clusterisés")
    parser.add_argument("trace_a", type=Path)
    parser.add_argument("trace_b", type=Path)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = compare_two_runs(args.trace_a, args.trace_b, n_boot=args.n_boot, seed=args.seed)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
