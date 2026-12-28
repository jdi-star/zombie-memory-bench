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

### EXP-000 — [À lancer — Jalon 0] — Sanity Check Infra Kaggle 2×T4
- **Objectif** : Vérifier que le notebook Kaggle exécute `evaluate.py` avec `intfloat/multilingual-e5-small` + un SLM 7B/8B à 0 € sans erreur mémoire ni timeout.
- **Statut** : `EN ATTENTE` (en attente de validation stratégie Jalon 0 + création `notebooks/run_kaggle.ipynb`).

### EXP-001 — [Planifiée — Jalon 1] — Baseline `SimpleRAG` (`pilot9`, 24 distracteurs, avec dates)
- **Hypothèse pré-enregistrée** : Sur `implicite` et `cross_update`, `t2_retrieval_recall` chutera face aux 24 distracteurs et aux leçons zombies `t1` plus proches lexicalement de la question, provoquant des erreurs `zombie_retrieval_miss`.
- **Statut** : `PLANIFIÉE`.

### EXP-002 — [Planifiée — Jalon 1] — Baseline `Mem0` (`pilot9`, 24 distracteurs, même SLM & embedder)
- **Hypothèse pré-enregistrée** : En `cross_update` (`L1|L2|L1`), la mise à jour arrivant dans une langue différente réduira la capacité de `Mem0` à relier et invalider les souvenirs dérivés écrits en `L1`.
- **Statut** : `PLANIFIÉE`.
