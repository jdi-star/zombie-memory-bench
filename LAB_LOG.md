# Lab Log — Zombie Memory Bench

> Journal immuable de toutes les expériences exécutées. Chaque expérience est enregistrée **avant** exécution (hypothèse + paramètres) puis complétée avec les chiffres bruts, y compris en cas d'échec ou de résultat négatif.

---

## Modèle d'entrée
```markdown
### EXP-XXX — [Date] — [Titre court]
- **Commit Git** : `...`
- **Plateforme / GPU** : Kaggle 2×T4 (0 €) / Local CPU
- **Système** : `rag` | `mem0` | `provenance_graph`
- **SLM** : `...` (`temperature=0.0`)
- **Embedder** : `intfloat/multilingual-e5-small`
- **Preset & Params** : `pilot9`, `num_distractors=24`, `top_k=4`, `use_dates=True`, `seed=42`
- **Hypothèse pré-enregistrée** : ...
- **Résultats bruts** (`summary_*.json`) : ...
- **Observations & Erreurs notables** : ...
```

---

## Expériences enregistrées

### EXP-000 — 2026-12-28 — Sanity Check Infra Kaggle 2×T4
- **Commit Git** : `c652e10`
- **Plateforme / GPU** : Kaggle 2× NVIDIA Tesla T4 (30 Go VRAM, CUDA 13.0, **0 €**)
- **SLM** : `qwen2.5:7b` via Ollama local (`temperature=0.0`)
- **Embedder** : `intfloat/multilingual-e5-small`
- **Statut** : **SUCCÈS** (5/5 tests unitaires + JSON structuré Ollama validé, `0 parse_error`).

### EXP-001 — 2026-12-28 — Baseline `SimpleRAG` (`pilot9`, 24 distracteurs, dates ISO)
- **Commit Git** : `c652e10` · **Fichier** : `results_kaggle_v2/summary_rag_pilot9_dated_20261228_215457.json`
- **Paramètres** : `pilot9` (10 scénarios × 9 conditions = 90 essais), `num_distractors=24`, `top_k=4`, `use_dates=True`, `seed=42`, `qwen2.5:7b`, `intfloat/multilingual-e5-small`.
- **Résultats bruts** :
  - **Global** : `joint_accuracy = 55.6 %` (50/90), **`zombie_rate = 42.2 %`** (38/90), **`control_retention = 100.0 %`** (90/90), `t2_retrieval_recall = 60.0 %`, `parse_error = 0`.
  - **Par régime** :
    - `monolingual` : `63.3 %` accuracy · **`30.0 %` zombie** · `73.3 %` recall `t2`
    - `cross_query` (`L1|L1|L2`) : `56.7 %` accuracy · **`43.3 %` zombie** · `60.0 %` recall `t2`
    - `cross_update` (`L1|L2|L1`) : **`46.7 %` accuracy** · **`53.3 %` zombie** · **`46.7 %` recall `t2`** *(pics à 60 % zombie sur `es|fr|es` et `fr|en|fr`)*
  - **Par type de changement** :
    - `explicite` : `75.6 %` accuracy · `24.4 %` zombie · `80.0 %` recall `t2`
    - `implicite` : **`35.6 %` accuracy** · **`60.0 %` zombie** · **`40.0 %` recall `t2`**
  - **Causes d’échec** : `ok: 50`, **`zombie_retrieval_miss: 35`**, `zombie_model_misuse: 3`, `other_error: 2`.
  - **Seuil de tri (`≥ 3/10`)** : `max = 2/10` (`fr|en|fr`: `S02`, `S03`) → `false` avec dates.

### EXP-003 — 2026-12-28 — Ablation `--no-dates` sur `SimpleRAG` (`pilot9`, 24 distracteurs)
- **Commit Git** : `c652e10` · **Fichier** : `results_kaggle_v2/summary_rag_pilot9_nodates_20261228_220213.json`
- **Résultats bruts** :
  - **Global** : `joint_accuracy = 60.0 %` (54/90), **`zombie_rate = 40.0 %`** (36/90), **`control_retention = 100.0 %`**, `t2_retrieval_recall = 66.7 %`, `parse_error = 0`.
  - **Par régime** :
    - `monolingual` : `73.3 %` accuracy · **`26.7 %` zombie** · `76.7 %` recall `t2`
    - `cross_query` : `63.3 %` accuracy · **`36.7 %` zombie** · `73.3 %` recall `t2`
    - `cross_update` : **`43.3 %` accuracy** · **`56.7 %` zombie** · **`50.0 %` recall `t2`** *(pic à **70 % zombie** sur `es|fr|es` !)*
  - **Par type** : `explicite` `75.6 %` (`24.4 %` zombie) vs `implicite` **`44.4 %`** (**`55.6 %` zombie**).
  - **Causes d’échec** : `ok: 54`, **`zombie_retrieval_miss: 30`**, `zombie_model_misuse: 6`.
  - **Seuil de tri (`≥ 3/10`)** : **`TRUE` (`3/10`) sur DEUX conditions `cross_update`** : `es|fr|es` (`S01`, `S02`, `S10`) et `fr|en|fr` (`S02`, `S07`, `S10`) !
  - **Observation empirique** : préfixer `[2026-MM-DD]` au texte dégrade légèrement le recall de `multilingual-e5-small` (`60.0 %` vs `66.7 %`), mais **sans dates**, le `cross_update` décroche encore plus nettement par rapport au monolingue (`73.3 %` → `43.3 %`, soit **-30 points** !).

### EXP-002 — 2026-12-28 — Baseline `Mem0` (`pilot9`)
- **Statut** : `ERREUR API mem0ai v1` sur `get_all(user_id=...)` (attend `filters={"user_id": ...}`). Correctif appliqué dans `src/systems/mem0_runner.py`, prêt pour relance Kaggle v3.
