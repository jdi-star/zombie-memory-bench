# Rapport Pilote Complet — `Zombie Memory Bench v0.4` (Phase 1 Clôturée : `EXP-001` à `EXP-005`)

Voir [METHODOLOGY.md](./METHODOLOGY.md), [LAB_LOG.md](./LAB_LOG.md) et [ROADMAP_LAB.md](./ROADMAP_LAB.md).  
Exécuté à **0 €** sur **Kaggle `2× NVIDIA T4`** (`qwen2.5:7b`, `temperature=0.0`, `intfloat/multilingual-e5-small`, `24` distracteurs trilingues, `top_k=4` strict, `seed=42`, `0 parse_error`).

## Tableau comparatif équitable à budget strict `top_k=4` (`n = 90` essais chacun, `pilot9`)

| Métrique | **`SimpleRAG`** (`EXP-001`, dates) | **`Mem0` strict** (`EXP-002b`, `top_k=4`) | **`FullContext`** (`EXP-004`, borne sup.) | **`ProvenanceGraph`** (`EXP-005`, décontaminé) |
| :--- | :---: | :---: | :---: | :---: |
| **`joint_accuracy`** *(MAJ + contrôle OK)* | 55,6 % | **42,2 %** `[24,4–58,9]` | **73,3 %** `[51,1–92,2]` | **67,8 %** `[45,6–86,7]` *(+25,6 pts vs Mem0)* |
| **`update_accuracy`** *(règle à jour)* | 55,6 % | 53,3 % | **73,3 %** | 67,8 % |
| **`zombie_rate`** *(souvenir périmé choisi)* | 42,2 % | **45,6 %** `[24,4–66,7]` | 18,9 % `[1,1–41,1]` | **6,7 %** `[0,0–16,7]` *(÷6,8 vs Mem0 ; ÷6,3 vs RAG)* |
| **`control_retention`** *(règle valide conservée)* | **100,0 %** | 86,7 % *(12 oublis)* | **100,0 %** | **100,0 %** *(0/90 faux positif)* |
| **`t2_retrieval_recall`** *(MAJ dans le contexte)* | 60,0 % | *N/A* | **100,0 %** | **98,9 %** *(miss : 35 → 1)* |
| **Monolingue** (`joint` / `zombie`) | 63,3 % / 30,0 % | 43,3 % / 46,7 % | 73,3 % / 20,0 % | 66,7 % / **3,3 %** |
| **Cross-Query** (`L1\|L1\|L2`) (`joint` / `zombie`) | 56,7 % / 43,3 % | 40,0 % / 46,7 % | 70,0 % / 20,0 % | **73,3 %** / **6,7 %** |
| **Cross-Update** (`L1\|L2\|L1`) (`joint` / `zombie`) | 46,7 % / 53,3 % | 43,3 % / 43,3 % | **76,7 %** / 16,7 % | 63,3 % / **10,0 %** |
| **Explicite** (`joint` / `zombie`) | 75,6 % / 24,4 % | 42,2 % / 42,2 % | **97,8 %** / 2,2 % | **91,1 %** / **6,7 %** |
| **Implicite** (`joint` / `zombie`) | 35,6 % / 60,0 % | 42,2 % / 48,9 % | 48,9 % / 35,6 % | 44,4 % / **6,7 %** *(23 abstentions)* |
| **Causes d’échec** | 35 miss, 3 misuse, 2 other | 27 audit, 12 fail, 12 ctrl, 1 other | 17 misuse, 7 other | **1 miss**, 5 misuse, **23 `unknown`** |

*(Les intervalles `[low–high]` sont les IC bootstrap 95 % clusterisés par scénario, `n_boot=2000`, `seed=42`, calculés via [src/stats.py](./src/stats.py). Note : `EXP-003` SimpleRAG sans dates = 60,0 % joint / 40,0 % zombie ; `EXP-002` Mem0 bugué `limit=20` = 54,4 % joint / 25,6 % zombie.)*

---

## Tests statistiques appariés (`src/stats.py`, McNemar exact)

- **`ProvenanceGraph` (`EXP-005`) vs `Mem0` strict (`EXP-002b`)** à budget strictement identique `top_k=4` :
  - **`joint_accuracy`** : **+25,6 pts** (`34` victoires vs `11`), **McNemar exact `p = 0.00082` (`p < 0.001`)**.
  - **`zombie_rate`** : **-38,9 pts** (`35` zombies évités vs `0` nouveau zombie !), **McNemar exact `p < 1e-10`** — et les IC bootstrap 95 % clusterisés par scénario **ne se chevauchent pas** (`[0,0–16,7 %]` vs `[24,4–66,7 %]`).
- **`ProvenanceGraph` (`EXP-005`) vs `FullContext` (`EXP-004`, 28 items dans le prompt)** :
  - **`zombie_rate`** : **-12,2 pts** (`13` zombies évités vs `2`), **McNemar exact `p = 0.0074` (`p < 0.01`)**.
  - **`joint_accuracy`** : `-5,6 pts` (`p = 0.44`, non significatif ; écart expliqué à 100 % par les 23 abstentions prudentes `unknown` dont 16 dues à `t0_rule` masqué).

---

## Les 4 découvertes scientifiques majeures (Phase 1 clôturée)

1. **À budget strict `top_k=4`, `Mem0` sur 7B SLM échoue massivement (`42,2 %` joint, `45,6 %` zombies, `12` contrôles oubliés)** : une fois le bug `limit=20` de `mem0ai` corrigé, `Mem0` fait **pire que `SimpleRAG`** (`42,2 %` vs `55,6 %`), s’effondre en espagnol (`es|es|es` : `20,0 %` joint / `60,0 %` zombies), coûte ~2h20 de GPU T4, et souffre de traduction silencieuse avec corruptions + instabilité JSON/500 sur 7B.
2. **`FullContext` (`EXP-004`) démontre que le zombie implicite n’est PAS qu’un bug de RAG** : en explicite, tout mettre dans le prompt monte à **97,8 %** (`zombie = 2,2 %`), mais en implicite `qwen2.5:7b` reste piégé par les leçons zombies **35,6 % du temps** (`17 zombie_model_misuse`) même quand `t0`, `t1` et `t2` sont tous présents.
3. **`ProvenanceGraphMemory` décontaminé (`EXP-005`, zéro fuite de prompt, IDs opaques) écrase les zombies à `6,7 %` avec `100 %` de rétention contrôle** : **0/90 fausse invalidation** sur les contrôles et **0** sur les 24 distracteurs ; `t2_retrieval_recall = 98,9 %` (`zombie_retrieval_miss` chute de 35 → 1).
4. **Diagnostic des 23 `other_error` de `ProvenanceGraph` (100 % = abstentions prudentes `unknown`)** : dans **16/23 cas**, `t0_rule` (contenant le repli) a été aussi masqué (`t0_rule_sup = 45/90`), amenant le SLM à s’abstenir prudemment plutôt que d’halluciner ou de choisir le zombie. Cette piste (*invalidation totale vs partielle*) sera calibrée exclusivement sur le split `dev (20)` de la Phase 2 (`N = 100`).

---

## Transition Phase 2 (`N = 100` scénarios : `20 dev / 80 test`)
- **Gate 1 validée** (tableau équitable des 4 systèmes + McNemar + IC bootstrap 95 % complets).
- **Déjà prêts pour Phase 2** : `src/stats.py`, `scripts/validate_dataset.py`, `data/scenarios_v1_dev.json` (`20/20`), `data/distractors_v1.json` (`100/100`), `data/scenarios_v1_test.json` (`20/80`, Lot 1/4).
- **Suite** : finir les Lots 2–4 du split `test` (`T21`–`T80`), calibrer `ProvenanceGraph` v0.5 sur `dev (20)`, taguer `v1.0-prereg`, et lancer la matrice finale sur `test (80)` (SLM 3B–4B vs 7B–8B).
