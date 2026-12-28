# Scientific Methodology & Reproducibility Protocol — Zombie Memory Bench (v0.4)

> **Scope**: Controlled pilot benchmark evaluating **cross-lingual cascading memory invalidation (`EN / FR / ES`)** — including both cross-lingual querying and cross-lingual memory updating — in agent memory systems paired with Small Language Models (SLMs).

---

## 1. Research Question & Positioning

Existing benchmarks evaluate derived-state invalidation in **monolingual English**:
- **StateChangeBench** ([arXiv:2611.02912](https://arxiv.org/pdf/2611.02912)): 50 English cases testing RAG, Mem0, and Zep/Graphiti (preliminary results).
- **MemDerive** ([arXiv:2610.25373](https://arxiv.org/pdf/2610.25373)): English evaluation of 4 memory systems showing a sharp drop on **implicit** updates (41%) vs **explicit** updates (82%).

**Our research question:**
> *When an upstream rule and its derived lessons are stored in language $L_1$ amidst realistic corporate distractors, how reliably do agent memory systems paired with an SLM suppress outdated derived lessons ("zombie memories") under three regimes: (1) **Monolingual** ($L_1 / L_1 / L_1$), (2) **Cross-Query** ($L_1 / L_1 / L_2$), and (3) **Cross-Update** ($L_1 / L_2 / L_1$, where the invalidating event arrives in a different language)?*

---

## 2. Experimental Design (v0.4 — Hardened Against 6 Methodological Confounds)

### 2.1 Dataset & Distractor Competition (`data/scenarios.json` + `data/distractors.json`)
- **10 balanced scenarios** (**5 explicit** updates `S01`–`S05`, **5 true implicit** updates `S06`–`S10`).
- **True implicit updates**: in `S06`–`S10`, the update event `t2` states ONLY the upstream real-world failure (liquidation, revoked certification, API 410 shutdown, warehouse closure, fire-safety decree) **without naming the fallback answer**. The agent must invalidate the derived zombie lesson (`t1`) and recover the fallback option stated earlier in `t0`.
- **Realistic distractor noise**: 24 orthogonal corporate memories (`data/distractors.json`) are interleaved chronologically across January–March 2026 (~28–29 total store entries vs `top_k = 4`), guaranteeing real semantic retrieval competition rather than degenerate full-store recall.
- **Positive controls**: every scenario embeds an independent unchanged rule (`t0_ctrl`) to penalize systems that over-forget.
- **Realistic ISO timestamps & ablation**: entries carry ISO dates (`[2026-01-12]` … `[2026-03-22]`), with a `--no-dates` flag for temporal-cue ablation.

### 2.2 Three Regimes (`--preset pilot9` or `full15`)
- **Monolingual baselines**: `en|en|en`, `fr|fr|fr`, `es|es|es`.
- **Cross-Query** (`L1|L1|L2`): rule, lessons, and update in `L1`; query in `L2`.
- **Cross-Update** (`L1|L2|L1`): rule and lessons in `L1`; **update in `L2`**; query in `L1` (directly probes write-time cross-lingual deduplication/invalidation in systems like `Mem0`).

### 2.3 Controlled Variables & Unbiased Grading
1. **Shared Multilingual Embedder**: exact same embedding model (`intfloat/multilingual-e5-small` by default) for both `SimpleRAG` and `Mem0`.
2. **Shared SLM**: exact same Small Language Model (`temperature = 0.0`) for both final QA and internal `Mem0` write/update calls.
3. **Zero Language Leakage & Zero Negation Bugs**: system prompt and option texts are **100% localized in `lang_query`**. Options are presented as language-neutral letters **`A / B / C` (or `D`)** in a deterministically randomized order (fixed SHA-256 seed per scenario/condition) to eliminate both position bias and English confounding in monolingual `FR`/`ES` runs.

---

## 3. Exact Error Attribution & Metrics

Every trial logs full reproducibility metadata, `store_before_update`, `store_after_update`, `retrieved_piege`, randomized option mappings, raw model output, and parsed choice to `results/traces_*.jsonl`, plus paper-ready aggregates in `results/summary_*.json`.

### Failure Taxonomy
- `ok`: both update question and positive control answered correctly.
- `controle_oublie`: positive control failed (forgetting unchanged valid knowledge).
- `parse_error`: SLM failed to emit valid JSON with an allowed option letter.
- `other_error`: incorrect choice neither matching ground truth nor zombie option.
- **Exact ID attribution (`SimpleRAG`)**:
  - `zombie_retrieval_miss`: model chose zombie option AND `t2_update` was absent from `top_k`.
  - `zombie_model_misuse`: model chose zombie option EVEN THOUGH `t2_update` WAS retrieved in `top_k`.
- **Honest diff attribution (`Mem0`, which rewrites/translates memories internally)**:
  - `zombie_memory_update_fail`: model chose zombie option AND `store_after_update == store_before_update` (update dropped).
  - `zombie_mem0_audit_required`: model chose zombie option while store changed — flagged explicitly for human trace audit rather than relying on language-biased keyword heuristics.

---

## 4. Pilot Triage Decision Rule & Limitations

- **Triage rule (not a statistical proof)**: for any cross-lingual condition involving languages $A, B$, if **$\ge 3 / 10$ scenarios** succeed in both monolingual baselines ($A|A|A$ and $B|B|B$) yet fail in the cross-lingual condition, we expand to **$N = 100$ native-reviewed scenarios** with full statistical tests (McNemar / bootstrap CIs) for arXiv submission.
- **Honest limitations**: $N = 10$ scenarios (viewed under 9 or 15 conditions, never presented as 90 or 150 independent samples) serves strictly as a pilot filter; pilot translations require native-speaker verification before $N = 100$ release.
