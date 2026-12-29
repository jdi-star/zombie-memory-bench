# Rapport Pilote — `Zombie Memory Bench v0.4` (`EXP-001` & `EXP-003`)

Voir aussi [METHODOLOGY.md](./METHODOLOGY.md) et [LAB_LOG.md](./LAB_LOG.md).

## Résultats `SimpleRAG` (`qwen2.5:7b` + `intfloat/multilingual-e5-small`, 24 distracteurs, `top_k=4`, 0 € sur Kaggle 2×T4)

| Régime (`n=30` chacun) | **EXP-001 (dates ISO)** Acc / **Zombie** / Recall `t2` | **EXP-003 (sans dates)** Acc / **Zombie** / Recall `t2` |
| :--- | :---: | :---: |
| **Monolingue** | **63,3 %** / **30,0 %** / 73,3 % | **73,3 %** / **26,7 %** / 76,7 % |
| **Cross-Query** (`L1\|L1\|L2`) | **56,7 %** / **43,3 %** / 60,0 % | **63,3 %** / **36,7 %** / 73,3 % |
| **Cross-Update** (`L1\|L2\|L1`) | **46,7 %** / **53,3 %** / 46,7 % | **43,3 %** / **56,7 %** / 50,0 % |
| **Explicite** (`n=45`) | **75,6 %** / **24,4 %** / 80,0 % | **75,6 %** / **24,4 %** / 88,9 % |
| **Implicite** (`n=45`) | **35,6 %** / **60,0 %** / 40,0 % | **44,4 %** / **55,6 %** / 44,4 % |

* **`control_retention = 100 %`** (`180/180`) · **`parse_error = 0`**.
* **Cause dominante** : `zombie_retrieval_miss` représente **87,5 %** des échecs en `EXP-001` (`35/40`) et **83,3 %** en `EXP-003` (`30/36`).
* **Seuil de tri (`≥ 3/10`)** : **`TRUE` (`3/10`)** en `EXP-003` sur `es|fr|es` (`S01`, `S02`, `S10`) et `fr|en|fr` (`S02`, `S07`, `S10`).
* **Suivant** : `EXP-002 (Mem0)` lancé en Kaggle v4 (commit `521a7da`, fix verrou Qdrant `on_disk=False`).
