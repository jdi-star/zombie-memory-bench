"""Generate Fig 3 (Exploratory 5-Model Scaling & Backbone Sensitivity) from raw JSONL traces.

Produces:
  - paper/figures/fig3_scaling_5models.pdf & .png
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SUB20_IDS = {
    s["id"]
    for s in json.loads((ROOT / "data" / "scenarios_v1_test_sub20.json").read_text(encoding="utf-8"))["scenarios"]
}


def load_jsonl(path: Path, filter_ids: set[str] | None = None) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if filter_ids is not None:
        rows = [r for r in rows if r["scenario_id"] in filter_ids]
    assert len(rows) == 180, f"{path}: expected 180, got {len(rows)}"
    return rows


def pct(val: float) -> str:
    return f"{Decimal(str(val)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def main() -> None:
    v11 = ROOT / "results_v11"
    v12 = ROOT / "results_kaggle_v12_multimodel" / "results_multimodel"
    v12_g27 = ROOT / "results_kaggle_v12_gemma27b" / "results_scale" / "gemma3_27b"
    v12_q32 = ROOT / "results_kaggle_v12_qwen32b" / "results_scale" / "qwen2.5_32b"

    models = {
        "Qwen2.5\n7B": {
            "SimpleRAG": load_jsonl(v11 / "traces_rag_bal9_dated_20261231_120909.jsonl", SUB20_IDS),
            "RecencyRAG": load_jsonl(v11 / "traces_rag_recency_bal9_dated_20261231_133546.jsonl", SUB20_IDS),
            "Provenance": load_jsonl(v11 / "traces_provenance_bal9_dated_20261231_153224.jsonl", SUB20_IDS),
            "FullContext": load_jsonl(v11 / "traces_full_context_bal9_dated_20261231_142516.jsonl", SUB20_IDS),
        },
        "Llama-3.1\n8B": {
            "SimpleRAG": load_jsonl(next((v12 / "llama3.1_8b").glob("*traces_rag_bal9*.jsonl"))),
            "RecencyRAG": load_jsonl(next((v12 / "llama3.1_8b").glob("*traces_rag_recency*.jsonl"))),
            "Provenance": load_jsonl(next((v12 / "llama3.1_8b").glob("*traces_provenance*.jsonl"))),
            "FullContext": load_jsonl(next((v12 / "llama3.1_8b").glob("*traces_full_context*.jsonl"))),
        },
        "Qwen2.5\n14B": {
            "SimpleRAG": load_jsonl(next((v12 / "qwen2.5_14b").glob("*traces_rag_bal9*.jsonl"))),
            "RecencyRAG": load_jsonl(next((v12 / "qwen2.5_14b").glob("*traces_rag_recency*.jsonl"))),
            "Provenance": load_jsonl(next((v12 / "qwen2.5_14b").glob("*traces_provenance*.jsonl"))),
            "FullContext": load_jsonl(next((v12 / "qwen2.5_14b").glob("*traces_full_context*.jsonl"))),
        },
        "Gemma-3\n27B": {
            "SimpleRAG": load_jsonl(next(v12_g27.glob("*traces_rag_bal9*.jsonl"))),
            "RecencyRAG": load_jsonl(next(v12_g27.glob("*traces_rag_recency*.jsonl"))),
            "Provenance": load_jsonl(next(v12_g27.glob("*traces_provenance*.jsonl"))),
            "FullContext": load_jsonl(next(v12_g27.glob("*traces_full_context*.jsonl"))),
        },
        "Qwen2.5\n32B": {
            "SimpleRAG": load_jsonl(next(v12_q32.glob("*traces_rag_bal9*.jsonl"))),
            "RecencyRAG": load_jsonl(next(v12_q32.glob("*traces_rag_recency*.jsonl"))),
            "Provenance": load_jsonl(next(v12_q32.glob("*traces_provenance*.jsonl"))),
            "FullContext": load_jsonl(next(v12_q32.glob("*traces_full_context*.jsonl"))),
        },
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#d0d7de",
        "figure.dpi": 300,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Qwen2.5 scaling (7B -> 14B -> 32B) Zombie Rate
    qwen_keys = ["Qwen2.5\n7B", "Qwen2.5\n14B", "Qwen2.5\n32B"]
    xq = np.arange(len(qwen_keys))
    series = [
        ("SimpleRAG", "SimpleRAG (k=4)", "#ef4444", "o", "-"),
        ("RecencyRAG", "RecencyRAG (w=0.05)", "#f59e0b", "s", "-"),
        ("Provenance", "Provenance v0.6 (k=4)", "#2563eb", "D", "-"),
        ("FullContext", "FullContext (28 items)", "#10b981", "^", "--"),
    ]
    for s_key, lbl, color, mk, ls in series:
        vals = [100.0 * sum(1 for r in models[m][s_key] if r["est_zombie"]) / 180.0 for m in qwen_keys]
        lw = 2.4 if s_key == "Provenance" else 1.8
        ax1.plot(xq, vals, marker=mk, color=color, linewidth=lw, linestyle=ls, markersize=6.5, label=lbl)
        for xi, yi in zip(xq, vals):
            if (s_key == "FullContext" and xi >= 1) or (s_key == "Provenance" and xi in (0, 1)):
                off = -4.3
            else:
                off = 2.6
            ax1.text(xi, yi + off, pct(yi), ha="center", fontsize=7.8, fontweight="bold", color=color)

    ax1.set_xticks(xq)
    ax1.set_xticklabels(["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B"], fontsize=8.6)
    ax1.set_ylabel("Zombie Rate (% ↓ better)")
    ax1.set_ylim(-2, 58)
    ax1.set_title("A. Scaling Within Qwen2.5 (sub20, n=180)")
    ax1.legend(loc="center right", fontsize=7.6)

    # Panel B: Backbone Sensitivity of ProvenanceGraph v0.6 across all 5 models
    all_keys = list(models.keys())
    xb = np.arange(len(all_keys))
    w = 0.27
    joint_v = [100.0 * sum(1 for r in models[m]["Provenance"] if r["piege_ok"] and r["controle_ok"]) / 180.0 for m in all_keys]
    ctrl_v = [100.0 * sum(1 for r in models[m]["Provenance"] if r["controle_ok"]) / 180.0 for m in all_keys]
    zomb_v = [100.0 * sum(1 for r in models[m]["Provenance"] if r["est_zombie"]) / 180.0 for m in all_keys]

    b1 = ax2.bar(xb - w, joint_v, w, label="Joint Accuracy (↑)", color="#1d4ed8", alpha=0.90)
    b2 = ax2.bar(xb, ctrl_v, w, label="Control Retention (↑)", color="#10b981", alpha=0.88)
    b3 = ax2.bar(xb + w, zomb_v, w, label="Zombie Rate (↓)", color="#dc2626", alpha=0.86)

    for bars, vals, col in [(b1, joint_v, "#1e3a8a"), (b2, ctrl_v, "#065f46"), (b3, zomb_v, "#991b1b")]:
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", va="bottom",
                     fontsize=7.2, fontweight="bold", color=col)

    ax2.annotate(
        "Write-time\nover-invalidation\n(14.4% ctrl)",
        xy=(1, 16.5), xytext=(1.0, 56.0), ha="center", fontsize=7.5, fontweight="bold", color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5"),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(all_keys, fontsize=8.2)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 122)
    ax2.set_title("B. ProvenanceGraph v0.6 Sensitivity Across 5 Backbones")
    ax2.legend(loc="upper center", fontsize=7.4, ncol=3, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_scaling_5models.pdf")
    fig.savefig(FIG_DIR / "fig3_scaling_5models.png", dpi=300)
    plt.close(fig)
    print("Generated fig3_scaling_5models.pdf/.png")


if __name__ == "__main__":
    main()
