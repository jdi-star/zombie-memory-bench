"""Generate publication-grade figures for Zombie Memory Bench v1.1 from raw JSONL traces.

Prerequisites:
  Download `traces_v11_bal9_jsonl.zip` from GitHub Release `v1.1`
  (https://github.com/jdi-star/zombie-memory-bench/releases/tag/v1.1) and extract
  the JSONL trace files into `results_v11/` before running this script.

Produces:
  - paper/figures/fig1_main_comparison.pdf & .png (Main Joint Accuracy & Zombie Rate with 95% clustered CIs)
  - paper/figures/fig2_regimes_errors.pdf & .png  (Left: Zombie rate by language regime; Right: Error-mode shift)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stats import cluster_bootstrap_ci

RESULTS_DIR = ROOT / "results_v11"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Exact v1.1-clean held-out test (N=80, bal9, n=720) trace files
TRACE_FILES = {
    "NoMemory\n(0 items)": RESULTS_DIR / "traces_no_memory_bal9_dated_20261231_113711.jsonl",
    "SimpleRAG\n(k=4)": RESULTS_DIR / "traces_rag_bal9_dated_20261231_120909.jsonl",
    "RecencyRAG\n(w=0.05, k=4)": RESULTS_DIR / "traces_rag_recency_bal9_dated_20261231_133546.jsonl",
    "Provenance v0.6\n(frozen, k=4)": RESULTS_DIR / "traces_provenance_bal9_dated_20261231_153224.jsonl",
    "FullContext\n(28 items, 7x)": RESULTS_DIR / "traces_full_context_bal9_dated_20261231_142516.jsonl",
}


def load_traces(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fmt_pct(value: float) -> str:
    return f"{Decimal(str(value)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def clustered_bootstrap_ci(rows: list[dict], key_fn, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    res = cluster_bootstrap_ci(
        rows,
        lambda ts: sum(1 for r in ts if key_fn(r)) / len(ts),
        n_boot=n_boot,
        seed=seed,
    )
    return res["point"] * 100.0, res["ci_low"] * 100.0, res["ci_high"] * 100.0


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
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


def make_fig1(data: dict[str, list[dict]]) -> None:
    labels = list(data.keys())
    joint_m, joint_lo, joint_hi = [], [], []
    zomb_m, zomb_lo, zomb_hi = [], [], []

    for lbl in labels:
        rows = data[lbl]
        jm, jlo, jhi = clustered_bootstrap_ci(rows, lambda r: r["piege_ok"] and r["controle_ok"])
        zm, zlo, zhi = clustered_bootstrap_ci(rows, lambda r: r["est_zombie"])
        joint_m.append(jm); joint_lo.append(jm - jlo); joint_hi.append(jhi - jm)
        zomb_m.append(zm); zomb_lo.append(zm - zlo); zomb_hi.append(zhi - zm)

    x = np.arange(len(labels))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    b1 = ax.bar(
        x - w / 2, joint_m, w,
        yerr=[joint_lo, joint_hi], capsize=3.5, error_kw={"elinewidth": 1.1, "ecolor": "#1f2937"},
        label="Joint Accuracy (↑ better)", color="#1d4ed8", alpha=0.90, edgecolor="#1e3a8a", linewidth=0.7,
    )
    b2 = ax.bar(
        x + w / 2, zomb_m, w,
        yerr=[zomb_lo, zomb_hi], capsize=3.5, error_kw={"elinewidth": 1.1, "ecolor": "#1f2937"},
        label="Zombie Rate (↓ better)", color="#dc2626", alpha=0.86, edgecolor="#991b1b", linewidth=0.7,
    )

    # Highlight equal-budget (k=4) zone
    ax.axvspan(0.5, 3.5, color="#f1f5f9", alpha=0.55, zorder=0)
    ax.text(2.0, 93.5, "Equal Retrieval Budget (top_k = 4)", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1"))

    for bar, val, hi in zip(b1, joint_m, joint_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, val + hi + 1.8, fmt_pct(val),
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1e3a8a")
    for bar, val, hi in zip(b2, zomb_m, zomb_hi):
        ax.text(bar.get_x() + bar.get_width() / 2, val + hi + 1.8, fmt_pct(val),
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#991b1b")

    # Significance annotation for Provenance vs RecencyRAG zombie reduction
    ax.annotate(
        "-39% zombies\nvs. RecencyRAG\n(p = 0.0005)",
        xy=(3 + w / 2, zomb_m[3] + zomb_hi[3] + 5.8),
        xytext=(3.22, 47.0),
        ha="center", fontsize=8.0, fontweight="bold", color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5"),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1, connectionstyle="arc3,rad=0.12"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 102)
    ax.set_title("Zombie Memory Bench v1.1 Held-Out Test (N = 80, bal9, n = 720, qwen2.5:7b)")
    ax.legend(loc="upper left", fontsize=8.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_main_comparison.pdf")
    fig.savefig(FIG_DIR / "fig1_main_comparison.png", dpi=300)
    plt.close(fig)


def make_fig2(data: dict[str, list[dict]]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left: Zombie rate across language regimes for 4 memory systems
    sys_order = [
        ("SimpleRAG\n(k=4)", "SimpleRAG (k=4)", "#ef4444", "o"),
        ("RecencyRAG\n(w=0.05, k=4)", "RecencyRAG (w=0.05)", "#f59e0b", "s"),
        ("Provenance v0.6\n(frozen, k=4)", "Provenance v0.6 (k=4)", "#2563eb", "D"),
        ("FullContext\n(28 items, 7x)", "FullContext (7x ceiling)", "#10b981", "^"),
    ]
    regimes = ["monolingual", "cross_query", "cross_update"]
    regime_labels = ["Monolingual\n(L1|L1|L1)", "Cross-Query\n(L1|L1|L2)", "Cross-Update\n(L1|L2|L1)"]
    x = np.arange(len(regimes))

    for key, short_lbl, color, marker in sys_order:
        rows = data[key]
        vals = []
        for reg in regimes:
            sub = [r for r in rows if r["regime"] == reg]
            vals.append(100.0 * sum(1 for r in sub if r["est_zombie"]) / len(sub))
        lw = 2.4 if "Provenance" in short_lbl else 1.8
        ls = "--" if "FullContext" in short_lbl else "-"
        ax1.plot(x, vals, marker=marker, color=color, linewidth=lw, linestyle=ls, markersize=6.5, label=short_lbl)
        for xi, yi in zip(x, vals):
            if key == "FullContext\n(28 items, 7x)":
                offset = -4.6
            elif key == "RecencyRAG\n(w=0.05, k=4)" and xi == 0:
                offset = -4.5
            else:
                offset = 2.4
            ax1.text(xi, yi + offset, fmt_pct(yi), ha="center", fontsize=7.8, fontweight="bold", color=color)

    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_labels, fontsize=8.5)
    ax1.set_ylabel("Zombie Rate (% ↓ better)")
    ax1.set_ylim(0, 68)
    ax1.set_title("A. Zombie Rate by Language Regime")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Right: Stacked error decomposition for equal-budget systems (n=720)
    eq_systems = [
        ("SimpleRAG\n(k=4)", "SimpleRAG\n(k=4)"),
        ("RecencyRAG\n(w=0.05, k=4)", "RecencyRAG\n(w=0.05)"),
        ("Provenance v0.6\n(frozen, k=4)", "Provenance\nv0.6 (k=4)"),
    ]
    cats = [
        ("zombie_retrieval_miss", "Zombie: t2 missed", "#b91c1c"),
        ("zombie_model_misuse", "Zombie: model misuse", "#f97316"),
        ("other_error", "Conservative abstention", "#64748b"),
        ("controle_oublie", "Forgotten control", "#a855f7"),
    ]
    x2 = np.arange(len(eq_systems))
    bottoms = np.zeros(len(eq_systems))

    for cat_key, cat_lbl, color in cats:
        counts = []
        for full_k, _ in eq_systems:
            c = Counter(r["cause_echec"] for r in data[full_k])
            counts.append(c.get(cat_key, 0))
        counts_arr = np.array(counts, dtype=float)
        ax2.bar(x2, counts_arr, 0.52, bottom=bottoms, label=cat_lbl, color=color, alpha=0.90, edgecolor="white", linewidth=0.6)
        for xi, val, bot in zip(x2, counts_arr, bottoms):
            if val >= 22:
                ax2.text(xi, bot + val / 2, f"{int(val)}", ha="center", va="center",
                         fontsize=8.2, fontweight="bold", color="white")
        bottoms += counts_arr

    for xi, tot in zip(x2, bottoms):
        ax2.text(xi, tot + 7, f"{int(tot)} err\n({tot/7.2:.1f}%)", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#1e293b")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([s for _, s in eq_systems], fontsize=8.6)
    ax2.set_ylabel("Error Count (out of 720 trials)")
    ax2.set_ylim(0, 400)
    ax2.set_title("B. Error-Mode Shift (Equal Budget k=4)")
    ax2.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_regimes_errors.pdf")
    fig.savefig(FIG_DIR / "fig2_regimes_errors.png", dpi=300)
    plt.close(fig)


def main() -> None:
    configure_style()
    data = {k: load_traces(p) for k, p in TRACE_FILES.items()}
    make_fig1(data)
    make_fig2(data)
    print("Generated figures in:", FIG_DIR)
    for f in sorted(FIG_DIR.iterdir()):
        print(f" - {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
