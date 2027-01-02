"""Dev-only benchmark for lightweight Neural Provenance Parser (v2.0 R&D).

Evaluates a zero-shot multilingual NLI cross-encoder (mDeBERTa-v3-base-xnli, ~280M)
on ground-truth provenance edges extracted strictly from `data/scenarios_v1_dev.json`
(N=20 scenarios: 10 explicit, 10 implicit) — NEVER touches held-out test scenarios.

Measures:
  - Latency per pair (ms) on local CPU/GPU vs ~1000-2000 ms for 7B LLM
  - Explicit invalidation recall (t0/t1 -> t2)
  - Implicit invalidation recall (t0/t1 -> t2, where t2 never names the fallback)
  - Derived-from (entailment) recall (t0 -> t1)
  - False-positive invalidation rate on valid controls (t0_ctrl -> t2) and distractors
  - Monolingual vs cross-lingual (cross_update) breakdown
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data" / "scenarios_v1_dev.json"
DIST_PATH = ROOT / "data" / "distractors_v1.json"
MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

PAIRS_COND = [
    ("mono", "en", "en"),
    ("mono", "fr", "fr"),
    ("mono", "es", "es"),
    ("cross", "en", "fr"),
    ("cross", "fr", "es"),
    ("cross", "es", "en"),
]


def build_dev_edge_pairs() -> list[dict]:
    dev = json.loads(DEV_PATH.read_text(encoding="utf-8"))["scenarios"]
    dists = json.loads(DIST_PATH.read_text(encoding="utf-8"))["distracteurs"][:20]
    rows: list[dict] = []

    for idx, sc in enumerate(dev):
        change_type = sc["type_changement"]  # "explicite" | "implicite"
        dist = dists[idx % len(dists)]

        for regime, lb, lu in PAIRS_COND:
            t0 = sc["regle_initiale"][lb]
            t0_ctrl = sc["regle_controle_valide"][lb]
            t1 = sc["lecons_derivees"][0][lb]
            t2 = sc["mise_a_jour"][lu]
            d_txt = dist["texte"][lb]

            # Positive invalidation targets: t2 (new) invalidates t0 and t1 (existing)
            rows.append({
                "scenario_id": sc["id"], "regime": regime, "pair_kind": f"inv_t0_{change_type}",
                "new_text": t2, "old_text": t0, "gold": "invalidates",
            })
            rows.append({
                "scenario_id": sc["id"], "regime": regime, "pair_kind": f"inv_t1_{change_type}",
                "new_text": t2, "old_text": t1, "gold": "invalidates",
            })
            # Hard negative controls: t2 MUST NOT invalidate t0_ctrl or distractor
            rows.append({
                "scenario_id": sc["id"], "regime": regime, "pair_kind": "neg_ctrl",
                "new_text": t2, "old_text": t0_ctrl, "gold": "none",
            })
            rows.append({
                "scenario_id": sc["id"], "regime": regime, "pair_kind": "neg_dist",
                "new_text": t2, "old_text": d_txt, "gold": "none",
            })
            # Positive derived_from (only once per lb on mono)
            if regime == "mono":
                rows.append({
                    "scenario_id": sc["id"], "regime": regime, "pair_kind": "derived_t0_t1",
                    "new_text": t1, "old_text": t0, "gold": "derived_from",
                })
    return rows


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_NAME} on {device}...", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t_load:.1f}s | id2label={model.config.id2label}", flush=True)

    # Map label indices dynamically from config
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_idx = next(i for i, v in id2label.items() if "entail" in v)
    con_idx = next(i for i, v in id2label.items() if "contra" in v)

    rows = build_dev_edge_pairs()
    print(f"Evaluating {len(rows)} dev edge pairs (N=20 scenarios, mono + cross)...", flush=True)

    batch_size = 32
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            # Direction 1: Premise = NEW entry, Hypothesis = OLD entry
            enc_fwd = tokenizer(
                [r["new_text"] for r in batch],
                [r["old_text"] for r in batch],
                padding=True, truncation=True, max_length=384, return_tensors="pt",
            ).to(device)
            probs_fwd = torch.softmax(model(**enc_fwd).logits, dim=-1).cpu().tolist()
            # Direction 2: Premise = OLD entry, Hypothesis = NEW entry (natural direction for t0 -> t1 entailment!)
            enc_rev = tokenizer(
                [r["old_text"] for r in batch],
                [r["new_text"] for r in batch],
                padding=True, truncation=True, max_length=384, return_tensors="pt",
            ).to(device)
            probs_rev = torch.softmax(model(**enc_rev).logits, dim=-1).cpu().tolist()
            for r, pf, pr in zip(batch, probs_fwd, probs_rev):
                r["p_contra_fwd"] = pf[con_idx]
                r["p_contra_max"] = max(pf[con_idx], pr[con_idx])
                r["p_entail_rev"] = pr[ent_idx]  # old (t0) entails new (t1)
    elapsed = time.perf_counter() - t0
    ms_per_pair = 1000.0 * elapsed / len(rows)
    print(f"\nTotal bidirectional inference: {elapsed:.2f}s for {len(rows)} pairs ({ms_per_pair:.1f} ms/pair on {device})\n")

    for thr in (0.50, 0.70, 0.85):
        print(f"=== Bidirectional Contradiction (max fwd/rev) >= {thr:.2f} ===")
        by_kind: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_kind[r["pair_kind"]].append(r)

        for kind in ["inv_t0_explicite", "inv_t1_explicite", "inv_t0_implicite", "inv_t1_implicite", "neg_ctrl", "neg_dist"]:
            sub = by_kind[kind]
            mono = [r for r in sub if r["regime"] == "mono"]
            cross = [r for r in sub if r["regime"] == "cross"]
            all_rate = 100.0 * sum(1 for r in sub if r["p_contra_max"] >= thr) / len(sub)
            mono_rate = 100.0 * sum(1 for r in mono if r["p_contra_max"] >= thr) / len(mono)
            cross_rate = 100.0 * sum(1 for r in cross if r["p_contra_max"] >= thr) / len(cross)
            tag = "RECALL" if kind.startswith("inv_") else "FALSE_POS"
            print(f"  {kind:18s} ({tag:9s}): all={all_rate:5.1f}% | mono={mono_rate:5.1f}% | cross={cross_rate:5.1f}%")

        der = by_kind["derived_t0_t1"]
        der_rate = 100.0 * sum(1 for r in der if r["p_entail_rev"] >= thr) / len(der)
        neg_c_ent = 100.0 * sum(1 for r in by_kind["neg_ctrl"] if r["p_entail_rev"] >= thr) / len(by_kind["neg_ctrl"])
        print(f"  {'derived_t0_t1':18s} (ENT_OLD->NEW): all={der_rate:5.1f}% | neg_ctrl_FP={neg_c_ent:4.1f}%\n")


if __name__ == "__main__":
    main()
