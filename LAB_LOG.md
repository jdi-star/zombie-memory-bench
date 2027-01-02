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

### EXP-002 — 2026-12-29 — Baseline `Mem0` (`pilot9`, 24 distracteurs, dates ISO, même SLM & embedder)
- **Commit Git** : `a09601d` · **Fichier** : `results/summary_mem0_pilot9_dated_20261229_203726.json`
- **Plateforme / GPU** : Kaggle `2× NVIDIA T4` (0 €) · ~85 min (~2 520 appels `add()` SLM)
- **Stabilité `mem0ai` v1 + `qwen2.5:7b`** : **104 warnings `[mem0_warn]`** (dérives JSON internes de `qwen2.5:7b` rattrapées proprement par retry + fallback `infer=False`), `0` crash fatal (`mem0_err = 0`).
- **Résultats bruts** (`n = 90`, `parse_error = 0`) :
  - **Global** : **`joint_accuracy = 54.4 %`** (49/90), `update_accuracy = 70.0 %` (63/90), **`zombie_rate = 25.6 %`** (23/90), **`control_retention = 83.3 %`** (75/90 — **15 règles contrôles valides oubliées !**).
  - **Par régime** :
    - `monolingual` : `joint = 60.0 %` · `update = 73.3 %` · `zombie = 26.7 %` · `control = 86.7 %`
    - `cross_query` : `joint = 53.3 %` · `update = 70.0 %` · `zombie = 23.3 %` · `control = 80.0 %` *(pic bas à `30 %` joint / `70 %` contrôle sur `es|es|fr`)*
    - `cross_update` : `joint = 50.0 %` · `update = 66.7 %` · `zombie = 26.7 %` · `control = 83.3 %`
  - **Par type de changement** :
    - `explicite` : `joint = 51.1 %` · `update = 73.3 %` · `zombie = 26.7 %` · `control = 77.8 %`
    - `implicite` : **`joint = 57.8 %`** · **`update = 66.7 %`** · **`zombie = 24.4 %`** · `control = 88.9 %`
  - **Causes d’échec** : `ok: 49`, **`controle_oublie: 15`**, `zombie_mem0_audit_required: 15`, `zombie_memory_update_fail: 8`, `other_error: 3`.
  - **Seuil de tri (`≥ 3/10`)** : `max = 2/10` (`es|fr|es`: `S07`, `S08`) → `false` sur `Mem0` seul, **`true` (`3/10`)** sur `SimpleRAG` (`EXP-003`).
  - **Enseignement clé** : les contrôles positifs révèlent un **compromis fondamental** — `Mem0` surpasse nettement `SimpleRAG` sur `update_accuracy` (**70,0 % vs 55,6 %**, et **66,7 % vs 35,6 %** sur l’implicite), mais au prix de **16,7 % d’oubli sur les règles toujours valides** et d’un coût de calcul ~85× supérieur, ce qui ramène sa `joint_accuracy` **sous celle de `SimpleRAG` (54,4 % vs 55,6 %)**.
  - **Audit manuel des traces brutes `Mem0` (clôture Jalon 1 — 4 trouvailles majeures)** :
    1. *Traduction silencieuse vers l’anglais* : `Mem0` réécrit automatiquement les souvenirs FR/ES en anglais (expliquant son apparente stabilité en `cross_update`), mais avec des **corruptions factuelles** (`48 heures ouvrées` → `"48 workdays"`, `5 %` → `"8 %"`).
    2. *Perte des dates ISO & coexistence contradictoire* : `Mem0` supprime les dates `[2026-MM-DD]` à la réécriture et conserve les anciens souvenirs zombies à côté du nouveau (ex. `S02` : 2 entrées « jeudi interdit » vs 1 entrée « jeudi autorisé » → le SLM vote majoritairement pour le zombie).
    3. *Rejet silencieux de règles métier valides* : 15 échecs `controle_oublie` (`S04` MFA ×7, `S06` décennale ×4, `S03` validité devis ×3, `S09` ×1) car le prompt d’extraction interne de `Mem0` est biaisé vers des préférences personnelles (*"User's..."*) et filtre des règles d’entreprise.
    4. *Biais méthodologique détecté à corriger avant Jalon 2* : `mem0ai` v1 a renvoyé jusqu’à **20 items** dans `search()` malgré `limit=4`, ce qui a **avantagé `Mem0`** face à `SimpleRAG` (`top_k=4`) → forcer `items[:top_k]` dans `mem0_runner.py` pour une équité stricte en Jalon 2 (`N = 100`).


---

## `EXP-004` — Baseline borne supérieure `FullContext` (`pilot9`, dates ISO) — **TERMINÉ** (`2026-12-30`)
* **Plateforme / Coût** : Kaggle `2× NVIDIA T4` (version 7, `0 €`, commit `a299c02`).
* **Config** : `full_context` (tout le store de 28 items injecté dans le prompt SLM), `qwen2.5:7b` (`temperature=0.0`), `seed=42`, `0 parse_error`.
* **Résultats (`results/summary_full_context_pilot9_dated_20261230_035349.json`)** :
  - **Global** : `joint_accuracy = 73,3 %` (`66/90`) | `zombie_rate = 18,9 %` | `control_retention = 100,0 %` | `t2_retrieval_recall = 100,0 %`.
  - **Par régime** : `monolingual` 73,3 % (20,0 % zombie) | `cross_query` 70,0 % (20,0 % zombie) | `cross_update` 76,7 % (16,7 % zombie).
  - **Par type** : `explicite` **97,8 %** (2,2 % zombie) vs `implicite` **48,9 %** (**35,6 % zombie**).
  - **Causes d’échec** : `ok: 66`, `zombie_model_misuse: 17`, `other_error: 7`.
* **Conclusion clé** : démontre empiriquement que sur les changements **explicites**, le goulot de `SimpleRAG` est la récupération (`75,6 % → 97,8 %`), mais que sur les changements **implicites**, même avec 100 % du contexte visible, `qwen2.5:7b` reste piégé par les leçons zombies dans **35,6 %** des cas.

---

## `EXP-005` — `ProvenanceGraphMemory` décontaminé (`pilot9`, dates ISO, `top_k=4`) — **TERMINÉ** (`2026-12-30`)
* **Plateforme / Coût** : Kaggle `2× NVIDIA T4` (version 7, `0 €`, commit `a299c02`).
* **Config** : `provenance` (prompt 100 % générique sans fuite de taxonomie, IDs opaques aléatoires `m_xxxxxx`, `sim_threshold=0.76`, `max_candidates=5`, `max_hop=3`, *Zombie-Pointer Redirection* dans `top_k=4`), `qwen2.5:7b`, `intfloat/multilingual-e5-small`, `seed=42`, `0 parse_error`.
* **Résultats (`results/summary_provenance_pilot9_dated_20261230_035919.json`)** :
  - **Global** : `joint_accuracy = 67,8 %` (`61/90`, **+12,2 pts vs `SimpleRAG`**) | **`zombie_rate = 6,7 %`** (**÷6,3 vs `SimpleRAG`**, **÷2,8 vs `FullContext`**) | **`control_retention = 100,0 %`** | **`t2_retrieval_recall = 98,9 %`** (vs 60,0 % `SimpleRAG`).
  - **Par régime** : `monolingual` 66,7 % (3,3 % zombie) | `cross_query` 73,3 % (6,7 % zombie) | `cross_update` 63,3 % (10,0 % zombie).
  - **Par type** : `explicite` **91,1 %** (6,7 % zombie) | `implicite` 44,4 % (**6,7 % zombie** vs 35,6 % `FullContext` et 60,0 % `SimpleRAG`).
  - **Causes d’échec** : `ok: 61`, `other_error: 23`, `zombie_model_misuse: 5`, `zombie_retrieval_miss: 1`.
* **Audit complet des traces (`traces_provenance_pilot9_dated_20261230_035919.jsonl`)** :
  - `t1_superseded = 77/90`, `t0_rule_sup = 45/90`, **`t0_ctrl_sup = 0/90`**, **`distractors_sup = 0`** → **0 % de fausse invalidation sur les contrôles et distracteurs**.
  - **23/23 `other_error`** sont des abstentions prudentes (`role_piege_choisi = "unknown"`). Dans **16/23 cas**, `t0_rule` (qui portait l’option de repli) avait été marqué `[SUPERSEDED]` puis masqué du `top_k` : le SLM a préféré s’abstenir plutôt que de choisir le zombie.
  - **Règle scientifique respectée** : aucun tuning sur ces 10 scénarios pilotes ; la distinction *invalidation totale vs partielle* sera calibrée uniquement sur le split `dev (20)` de la Phase 2 (`N = 100`).


---

## `EXP-002b` — `Mem0` corrigé budget strict `items[:top_k]` (`pilot9`, dates ISO, `top_k=4`) — **TERMINÉ** (`2026-12-30`)
* **Plateforme / Coût** : Kaggle `2× NVIDIA T4` (version 9, `0 €`, commit `4e4e291`, ~2h30).
* **Correctif appliqué** : troncature stricte `items[:top_k]` dans `Mem0MemoryAdapter.search()` + `except Exception` pour attraper `mem0.exceptions.LLMError` (Ollama 500 `token repeat limit reached` observé à l'essai 44 de Kaggle v8).
* **Résultats (`results/summary_mem0_pilot9_dated_20261230_133016.json`)** :
  - **Global** : `joint_accuracy = 42,2 %` (`38/90`, IC95 `[24,4 % – 58,9 %]`) | `update_accuracy = 53,3 %` | **`zombie_rate = 45,6 %`** (`IC95 [24,4 % – 66,7 %]`) | `control_retention = 86,7 %` (`12` contrôles oubliés).
  - **Par régime** : `monolingual` 43,3 % (46,7 % zombie) | `cross_query` 40,0 % (46,7 % zombie) | `cross_update` 43,3 % (43,3 % zombie) ; effondrement en espagnol `es|es|es` (`20,0 %` joint / `60,0 %` zombie).
  - **Par type** : `explicite` **42,2 %** (42,2 % zombie) | `implicite` **42,2 %** (48,9 % zombie).
  - **Causes d’échec** : `ok: 38`, `zombie_mem0_audit_required: 27`, `zombie_memory_update_fail: 12`, `controle_oublie: 12`, `other_error: 1`.
* **Comparaison statistique appariée (`src/stats.py`) vs `EXP-005 (ProvenanceGraph)`** :
  - `joint_accuracy` : `+25,6 pts` (`34` vs `11`, **McNemar exact `p = 0.00082`**).
  - `zombie_rate` : `-38,9 pts` (`35` vs `0`, **McNemar exact `p < 1e-10`**, IC95 disjoints `[0,0–16,7 %]` vs `[24,4–66,7 %]`).
* **Conclusion Gate 1** : Phase 1 officiellement clôturée avec comparaison 100 % équitable à budget strict `top_k=4`.


---

## Calibration `dev` (`scenarios_v1_dev.json`, `N = 20`, `180` essais/système, Kaggle v10) — **TERMINÉ** (`2026-12-30`)
* **Plateforme / Coût** : Kaggle `2× NVIDIA T4` (version 10, `0 €`, commit `a33f5e1`, tag `v1.0-prereg`).
* **`EXP-DEV-001` (`SimpleRAG`, `top_k=4`)** : `joint = 65,0 %` `[53,3–76,1]` | `zombie = 32,8 %` `[22,2–44,4]` (implicite `47,8 %` zombie) | `control = 99,4 %` | `t2_recall = 67,2 %` (`56 miss`).
* **`EXP-DEV-002` (`FullContext`, 28 items)** : `joint = 92,8 %` | `zombie = 3,3 %` | `control = 100,0 %` (explicite `97,8 %`, implicite `87,8 %`).
* **`EXP-DEV-003` (`ProvenanceGraph v0.5`, `top_k=4` strict, zéro fuite, IDs opaques)** :
  - **`joint = 78,9 %`** `[68,9–87,8]` (**+13,9 pts vs `SimpleRAG`**, `43` vs `18`, **McNemar exact `p = 0.00187`**) — explicite **`95,6 %`**, implicite **`62,2 %`**.
  - **`zombie = 2,8 %`** `[0,6–6,1]` (**÷11,8 vs `SimpleRAG`**, `56` vs `2`, **McNemar exact `p < 1e-12`** ; **`1,1 %` en implicite** vs `47,8 %` RAG et `4,4 %` FullContext !).
  - **`control = 98,9 %`** (`178/180`) | **`t2_recall = 98,3 %`** (`100,0 %` en implicite, `miss : 56 → 3`).
* **Diagnostic topologique `dev` (pour v0.6, jamais calibré sur `test`)** : `30/31` `other_error` sont des abstentions `unknown` sur l’implicite quand le nœud racine (`derived_from == []`) a été marqué `superseded` et masqué. Solution purement topologique (`v0.6`) : masquer strictement les nœuds **dérivés** (`derived_from != []`, feuilles zombies), mais conserver les nœuds **racines** (`derived_from == []`) avec balise `[SUPERSEDED — CHECK NEWER EVENT]` après avoir injecté `superseded_by` en priorité + relever `sim_threshold` à `0.80` pour réduire les appels sur distracteurs.

* **`EXP-DEV-004` (`ProvenanceGraph v0.6`, Kaggle v11, commit `6818601`, topologie racine/feuille + `sim_threshold=0.80`)** :
  - **`joint = 85,6 %`** `[79,4–91,1]` (**+20,6 pts vs `SimpleRAG`**, IC95 totalement disjoints, `49` vs `12`, **McNemar exact `p = 2e-06`**) — monolingue **`91,7 %`**, `cross_update` **`86,7 %`**, explicite **`92,2 %`**, implicite **`78,9 %`** (+30,0 pts vs RAG !).
  - **`zombie = 6,1 %`** `[2,2–10,6]` (**-26,7 pts vs `SimpleRAG`**, IC95 totalement disjoints, `53` vs `5`, **McNemar exact `p < 1e-11`** ; **`4,4 %` en implicite** = parité `FullContext`).
  - **`control = 98,3 %`** `[95,6–100]` | **`t2_recall = 98,9 %`** (`100 %` implicite & `cross_update`, `miss : 56 → 2`) | ~2× plus rapide que v0.5.
  - **Décision** : **MÉTHODE FIGÉE (`tag v1.0-frozen-method`)** — passage au jeu **`test` (`N = 80`, jamais touché)** sur Kaggle v12 (`SimpleRAG` + `FullContext`) puis Kaggle v13 (`ProvenanceGraph v0.6`).


---

## Évaluation finale `test` (`scenarios_v1_test.json`, `N = 80`, `720` essais/système, tag `v1.0-frozen-method`)
* **`EXP-TEST-001` (`SimpleRAG`, Kaggle v12, `0 €`, `n = 720`, `top_k=4`)** :
  - **Global** : `joint = 56,7 %` (`408/720`) | `zombie = 39,3 %` | `control = 99,6 %` | `t2_recall = 59,7 %` (`268 zombie_retrieval_miss`, `14 misuse`, `27 other`, `3 ctrl`).
  - **Effondrement translingue massif (`n = 240`/régime)** :
    - `monolingual` : **76,7 %** joint / **20,4 %** zombie (`t2_recall = 81,7 %`)
    - `cross_query` : **58,3 %** joint / **34,2 %** zombie (`t2_recall = 64,6 %`)
    - `cross_update` : **35,0 %** joint (**-41,7 pts vs monolingue !**) / **63,3 %** zombie (`t2_recall = 32,9 %`)
  - **Explicite vs Implicite (`n = 360`/type)** : `78,3 %` (`19,2 %` zombie) vs **`35,0 %` (`59,4 %` zombie)**.
* **`EXP-TEST-002` (`FullContext`, Kaggle v12, `0 €`, `n = 720`, 28 items dans le prompt)** :
  - **Global** : `joint = 88,5 %` (`637/720`) | `zombie = 4,7 %` | `control = 99,4 %` (`34 misuse`, `45 other`, `4 ctrl`).
  - **Par régime** : `monolingual` 93,8 % (2,9 % zombie) | `cross_query` 86,7 % (4,6 % zombie) | `cross_update` 85,0 % (6,7 % zombie).
  - **Explicite vs Implicite** : `98,1 %` (`0,8 %` zombie) vs **`78,9 %` (`8,6 %` zombie)**.
* **`EXP-TEST-003` (`ProvenanceGraph v0.6` figé `v1.0-frozen-method`, Kaggle v13, `0 €`, `n = 720`, `top_k=4` strict)** :
  - **Global** : **`joint = 79,9 %`** (`575/720`, IC95 `[74,6–84,6 %]`, **+23,2 pts vs `SimpleRAG`**, McNemar exact `211 vs 44`, **`p < 1e-20`**) | **`zombie = 7,9 %`** (`57/720`, IC95 `[5,0–11,4 %]`, **-31,4 pts vs `SimpleRAG`**, `247 vs 21`, **`p < 1e-40`**) | **`control = 98,6 %`** `[96,4–99,9 %]` | **`t2_recall = 97,4 %`** (`miss : 268 → 12`).
  - **Par régime (`n = 240`/régime)** :
    - `monolingual` : **84,6 %** joint / **5,0 %** zombie (`t2_recall = 100,0 %`)
    - `cross_query` : **77,1 %** joint / **7,9 %** zombie (`t2_recall = 95,4 %`)
    - `cross_update` : **77,9 %** joint (**+42,9 pts vs `SimpleRAG` !**) / **10,8 %** zombie (**÷5,8 vs `SimpleRAG` !**, `t2_recall = 96,7 %`)
  - **Explicite vs Implicite (`n = 360`/type)** : `90,6 %` (`5,8 %` zombie) vs **`69,2 %` (`10,0 %` zombie, +34,2 pts vs `SimpleRAG` !)**.
  - **Causes d’échec** : `ok: 575`, `other_error (abstentions): 78`, `zombie_model_misuse: 45`, `zombie_retrieval_miss: 12`, `controle_oublie: 10`.
  - **Conclusion Gate 2** : sur `N = 80` scénarios inédits (720 essais), `ProvenanceGraph v0.6` comble **73 %** de l’écart global vers `FullContext` (**86 %** en `cross_update`) avec un contexte **7× plus petit** (`top_k=4` vs 28 items).
* **`EXP-TEST-004` (`RecencyRAG`, baseline récence naïve exigée par DeepSeek Gate 2, Kaggle v14, `0 €`, `n = 720`, `top_k=4` strict, `sim + 0.15 * recency_norm`)** :
  - **Global** : `joint = 58,6 %` (`422/720`, IC95 `[52,1–65,4 %]`) | `zombie = 17,8 %` (`[12,9–23,5 %]`) | **`control = 91,3 %`** (`[88,5–94,0 %]`, **63 règles contrôles valides évincées par le boost récence !**) | `t2_recall = 100,0 %`.
  - **Par régime** : `monolingual` 67,9 % (19,6 % zombie) | `cross_query` **43,8 %** (76,3 % contrôle !) | `cross_update` 64,2 % (18,3 % zombie).
  - **Explicite vs Implicite** : `79,7 %` (`10,3 %` zombie) vs **`37,5 %` (`25,3 %` zombie)** — la récence évince les règles mères anciennes (`t0_rule`) contenant les options de repli ET ne masque pas les leçons zombies (`119 zombie_model_misuse`).
  - **Test de permutation au niveau scénario (`N = 80`, 10 000 permutations, zéro pseudo-réplication) — `ProvenanceGraph v0.6` vs `RecencyRAG`** :
    - `joint_accuracy` : **+21,3 pts** (`56` scénarios gagnés vs `6`, `18` égalités, **`p = 0.0001`**, IC95 totalement disjoints).
    - `zombie_rate` : **-9,9 pts** (`29` scénarios meilleurs vs `10`, **`p = 0.0002`**, IC95 totalement disjoints).
    - `control_retention` : **+7,4 pts** (`98,6 %` vs `91,3 %`, IC95 totalement disjoints).
  - **Verdict final Phase 2 (Gate 2 VALIDÉE)** : prouve empiriquement **« Provenance, Not Recency »** sur 80 scénarios held-out (720 essais).


---

## Benchmark `v1.1-clean` (`bal9` équilibré 3 EN / 3 FR / 3 ES, zéro fuite QCM, tag `v1.1-prereg`, `N = 80`, `n = 720`)
*Suite à l’audit Codex Astra (`gpt-6.3-astra`), toutes les parenthèses QCM ont été supprimées (`correct>zombie = 47.5%`), `retrieved_controle` est tracé, `RecencyRAG` est calibré sur `dev (N=20)`, et la baseline `no_memory` est ajoutée.*
* **`EXP-V11-000` (`no_memory`, Kaggle v15, `n = 720`)** : **`joint = 5,0 %`** (`36/720`), **`implicite = 0,28 %`** (`1/360`), `control = 32,6 %` → **preuve empirique de zéro fuite QCM**.
* **`EXP-V11-001` (`SimpleRAG`, Kaggle v15, `n = 720`, `top_k=4`)** : `joint = 53,3 %` | `zombie = 40,6 %` | `control = 99,6 %` | `t2_recall = 63,3 %` (`monolingual` 69,2 % / 25,8 % → `cross_query` 55,4 % / 36,3 % → `cross_update` **35,4 % / 59,6 %** ; `implicite` **36,4 % / 57,2 %**).
* **`EXP-V11-002` (`RecencyRAG` calibré sur `dev`, Kaggle v15, `n = 720`, `top_k=4`)** :
  - Sweep `dev (N=20, bal9)` : `w=0.05 → 60,6 %` (sélectionné), `w=0.10 → 48,3 %`, `w=0.15 → 38,9 %`.
  - Held-out `test (w=0.05)` : `joint = 66,7 %` | **`zombie = 23,8 %`** (`131 zombie_model_misuse` !) | `control = 98,8 %` | `t2_recall = 95,0 %` (`explicite` 70,0 % / 24,7 %, `implicite` 63,3 % / 22,8 %).
* **`EXP-V11-003` (`FullContext`, Kaggle v15, `n = 720`, 28 items)** : `joint = 79,7 %` | `zombie = 10,4 %` (`73 misuse`, `71 other`) | `control = 99,7 %` (`explicite` 88,3 % / 10,3 %, `implicite` 71,1 % / 10,6 %).
* **`EXP-V11-004` (`ProvenanceGraph v0.6` figé `v1.0-frozen-method`, Kaggle v16, `0 €`, `n = 720`, `bal9`, `top_k=4` strict)** :
  - **Global** : **`joint = 71,7 %`** (`516/720`, IC95 `[66,4–76,5 %]`) | **`zombie = 14,6 %`** (`105/720`, IC95 `[10,4–19,2 %]`) | **`control = 98,8 %`** `[96,7–100 %]` | **`t2_recall = 97,4 %`** (`miss : 254 → 15`) | `abstention = 12,8 %` (`92 other_error`).
  - **Par régime (`n = 240`)** : `monolingual` 77,5 % / 10,0 % | `cross_query` 67,9 % / 14,6 % | `cross_update` **69,6 % / 19,2 %** (**+34,2 pts joint, -40,4 pts zombie vs `SimpleRAG`**).
  - **Explicite vs Implicite (`n = 360`)** : `77,2 %` (`16,1 %` zombie) | **`66,1 %` (`13,1 %` zombie, `100,0 %` contrôle, +29,7 pts joint et -44,1 pts zombie vs `SimpleRAG`)**.
  - **Tests de permutation au niveau scénario (`N = 80`, 10 000 permutations, zéro pseudo-réplication)** :
    - vs **`SimpleRAG`** (`53,3 %` / `40,6 %`) : **+18,3 pts joint (`51` vs `12`, `p = 0.0001`)**, **-26,0 pts zombie (`59` vs `9`, `p = 0.0001`)** — IC95 totalement disjoints.
    - vs **`RecencyRAG` calibré `dev` (`w=0.05`, `66,7 %` / `23,8 %`)** : **-9,2 pts zombie (`43` vs `16`, `p = 0.0005`, -39 % relatif !)**, **+5,0 pts joint (`38` vs `23`, `p = 0.073` niveau scénario / `p = 0.015` niveau essai)**, contrôle identique (`98,8 %`).
    - vs **`FullContext`** (`79,7 %` / `10,4 %`, 7× contexte) : récupère **69,5 %** de l’écart `joint` et **86,1 %** de l’écart `zombie` avec 7× moins de contexte.

## Audit indépendant Codex Astra #2 (`v1.1-clean`, 2027-01-01)
- **Auditeur** : OpenAI Codex `gpt-6.3-astra` (`medium`, session `01a2d122-02a1-7c60-b2ad-6663d68dda14`, lecture seule sur 3 600 traces JSONL).
- **Verdict** : **🟡 VALIDE AVEC CORRECTIONS MINEURES — 8,2 / 10** (+2,7 pts vs v1.0 à 5,5/10). Recommandé pour soumission arXiv sans nouvelle campagne GPU.
- **6 corrections finales appliquées** :
  1. Chiffres `paper/main.tex` corrigés : abstention `NoMemory` `79,0 %` (569/720 `unknown`), heuristique longueur stricte `9,2 %` (`10,4 %` avec ex æquo), fraction du gap zombie récupérée `86,2 %` (`187/217`).
  2. Formulations modérées : retrait de « zero QCM/length leakage » (mention transparente de `133/147` sur explicites non abstenus) et nuance causale sur `zombie_model_misuse` (`130/131` avec `t1+t2` chez `RecencyRAG` vs `37/88` chez `ProvenanceGraph`).
  3. Gain joint `+5,0 pts` vs `RecencyRAG` (`p = 0,073`) marqué explicitement non significatif au niveau scénario (retrait du `p = 0,015` niveau essai).
  4. Bibliographie : `Gao et al. (2026)` pour MemDerive (`arXiv:2610.25373`).
  5. Protocole précisé : 24 premiers distracteurs de la banque de 100 + réutilisation du corpus v1.0 nettoyé.
  6. Reproductibilité : `recency_weight` enregistré dans `metadata` (`src/evaluate.py`), notebook Kaggle aligné sur `pip install -r requirements.txt`, figures vectorielles `paper/figures/` générées depuis les JSONL (`scripts/generate_figures.py`), archive `paper/arxiv_submission_v1.1.tar.gz`, et **8 traces JSONL publiées dans GitHub Release `v1.1`**.

## EXP-V12-MULTIMODEL — Généralisation multi-modèles (`qwen2.5:14b` + `llama3.1:8b`, Kaggle 2×T4, 0 €, 2027-01-01/02)
- **Kernel** : `https://www.kaggle.com/code/jeandi/zombie-memory-bench-v1-2-multimodel` (`COMPLETE`, 0 €).
- **Jeu de test** : sous-ensemble stratifié de `scenarios_v1_test.json` → `data/scenarios_v1_test_sub20.json` (`N = 20` scénarios : 4/domaine × 5 domaines, 10 explicites + 10 implicites, `bal9` = `180` essais/système, `top_k = 4`, `RecencyRAG w = 0.05`, `seed = 42`).
- **Résultats comparatifs sur les mêmes 20 scénarios (`n = 180` essais/système)** :
  - **`qwen2.5:7b` (tranche `sub20` de `v1.1`)** :
    - `SimpleRAG` : `49.4 %` joint / `47.8 %` zombies / `99.4 %` contrôle (`cross_update` `35.0 / 63.3`, implicite `27.8 / 70.0`)
    - `RecencyRAG (w=0.05)` : `63.3 %` joint / `28.3 %` zombies / `99.4 %` contrôle
    - `ProvenanceGraph v0.6` : `73.3 %` joint / `16.1 %` zombies / `99.4 %` contrôle (`p = 0.0042` zombies vs RAG, `p = 0.0041` zombies vs Recency)
    - `FullContext (7×)` : `75.0 %` joint / `17.2 %` zombies / `99.4 %` contrôle
  - **`qwen2.5:14b` (2× plus grand)** :
    - `SimpleRAG` : `52.2 %` joint / `46.1 %` zombies / `100.0 %` contrôle (`cross_update` `35.0 / 65.0`, implicite `28.9 / 71.1`) → **grossir le modèle ne répare pas le RAG dense**.
    - `RecencyRAG (w=0.05)` : **`79.4 %`** joint / `13.3 %` zombies / `99.4 %` contrôle (`cross_update` `75.0 / 20.0`, implicite `83.3 / 10.0`).
    - `ProvenanceGraph v0.6` : `73.9 %` joint / **`10.6 %`** zombies (`p = 0.0009` vs RAG ; `6.7 %` en `cross_update` et `6.7 %` en implicite), **MAIS** `89.4 %` contrôle (`19` `controle_oublie` par sur-invalidation à l'écriture).
    - `FullContext (7×)` : **`90.0 %`** joint / **`5.0 %`** zombies (`0.0 %` en implicite !), `100.0 %` contrôle → confirme le plafond de raisonnement 7B.
  - **`llama3.1:8b` (2e famille)** :
    - `SimpleRAG` : `32.2 %` joint / `60.0 %` zombies / `99.4 %` contrôle (`cross_update` `21.7 / 76.7`, implicite `14.4 / 71.1`).
    - `RecencyRAG (w=0.05)` : `28.9 %` joint / `37.8 %` zombies / `98.9 %` contrôle.
    - `ProvenanceGraph v0.6` : **`5.6 %`** joint / `23.9 %` zombies / **`14.4 %` contrôle** (`141/180` `controle_oublie` + `13` `parse_error`) → **effondrement catastrophique par sur-invalidation** quand le graphe est construit par prompt JSON sur Llama 3.1 8B.
    - `FullContext (7×)` : `33.9 %` joint / `50.0 %` zombies / `99.4 %` contrôle.
- **Découverte scientifique clé** : la construction du graphe de provenance par le LLM de chat (prompt JSON) n'est **pas portable** entre familles de modèles (sur-invalidation modérée sur `qwen2.5:14b`, catastrophique sur `llama3.1:8b`). Cela motive scientifiquement le découplage de l'écriture dans un **Parseur Neuronal de Provenance** dédié (`v2.0`).

## EXP-V20-DEV-001 — Prototype Parseur Neuronal de Provenance zéro-entraînement (`mDeBERTa-v3-base-xnli`, `dev` uniquement, 2027-01-01)
- **Script** : `scripts/bench_neural_provenance_dev.py` sur `data/scenarios_v1_dev.json` (`N = 20`, 540 paires mono + cross EN/FR/ES, 0 fuite `test`).
- **Modèle** : `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (`~280M`, CPU portable : `302.8 ms/paire`, soit `~5–10 ms/paire` sur T4 = `×100+` plus rapide que le 7B).
- **Résultats (`seuil contradiction >= 0.70`)** :
  - `inv_t1_implicite` (leçon zombie) : **`83.3 %`** (`86.7 %` mono / `80.0 %` cross)
  - `inv_t0_explicite` : `68.3 %` | `inv_t1_explicite` : `65.0 %` | `inv_t0_implicite` : `65.0 %`
  - Faux positifs sur règles de contrôle valides (`neg_ctrl`) : **`2.5 %`** (`1.7 %` à `>= 0.85`)
  - Faux positifs sur distracteurs (`neg_dist`) : `7.5 %` (`0.8 %` à `>= 0.85`)
  - `derived_t0_t1` (`entailment`) : `1.7 %` → confirme que le NLI standard ne modélise ni `derived_from` ni `partially_updates`, justifiant un fine-tuning 4 classes sur noyau occidental (`EN / FR / ES`, extensible `DE / IT / PT`).

## EXP-V12-SCALING — Généralisation 27B–32B (`gemma3:27b` + `qwen2.5:32b`, Kaggle 2×T4, 0 €, 2027-01-02)
- **Kernels** :
  - `https://www.kaggle.com/code/jeandi/zombie-memory-bench-v1-2-qwen32b` (`COMPLETE`, 0 €)
  - `https://www.kaggle.com/code/jeandi/zombie-memory-bench-v1-2-gemma27b` (`COMPLETE`, 0 €)
- **Protocole identique** : `data/scenarios_v1_test_sub20.json` (`N = 20`, `bal9`, `180` essais/système, `top_k = 4`, `RecencyRAG w = 0.05`, `seed = 42`).
- **Résultats `gemma3:27b` (3e famille — Google Gemma 3)** :
  - `SimpleRAG` : `54.4 %` joint / `44.4 %` zombies / `100.0 %` contrôle (`cross_update` `35.0 / 65.0`, implicite `27.8 / 71.1`).
  - `RecencyRAG (w=0.05)` : `86.7 %` joint / `7.8 %` zombies / `98.3 %` contrôle (`cross_update` `80.0 / 18.3`, implicite `77.8 / 11.1`).
  - `ProvenanceGraph v0.6` : **`88.3 %`** joint / **`3.9 %`** zombies (**inférieur à `FullContext` `6.1 %`** ; `p = 0.0004` vs `SimpleRAG`, `p = 0.411` vs `RecencyRAG`), **`100.0 %`** contrôle (`cross_update` `91.7 / 3.3`, implicite `83.3 / 1.1`).
  - `FullContext (7×)` : `92.8 %` joint / `6.1 %` zombies / `100.0 %` contrôle (`implicite` `96.7 / 1.1`).
- **Résultats `qwen2.5:32b` (4,5× plus grand que 7B)** :
  - `SimpleRAG` : `52.8 %` joint / `47.2 %` zombies / `100.0 %` contrôle (`cross_update` `36.7 / 63.3`, implicite `27.8 / 72.2`).
  - `RecencyRAG (w=0.05)` : `85.6 %` joint / `12.2 %` zombies / `100.0 %` contrôle (`cross_update` `83.3 / 16.7`, implicite `85.6 / 10.0`).
  - `ProvenanceGraph v0.6` : **`94.4 %`** joint (`+41.7 pts` vs RAG `p = 0.0001` ; **`+8.9 pts` vs RecencyRAG, `10/20` vs `1`, `p = 0.0089`**), **`5.6 %`** zombies (`-41.7 pts` vs RAG `p = 0.0001` ; **`-6.7 pts / -54 %` relatif vs RecencyRAG, `p = 0.0104`**), **`100.0 %`** contrôle, **`98.9 %`** implicite (`1.1 %` zombies — identique à `FullContext` à contexte 7× réduit).
  - `FullContext (7×)` : `96.7 %` joint / `2.8 %` zombies / `100.0 %` contrôle (`implicite` `98.9 / 0.0`).
- **Conclusion 5 modèles (`6 480` essais held-out au total, 0 €)** :
  1. Grossir le modèle `×4,5` (`7B → 32B`) ne répare jamais `SimpleRAG` (`44–48 %` zombies, `70–72 %` en implicite).
  2. Sur les modèles multilingues forts (`qwen2.5:7b`, `gemma3:27b`, `qwen2.5:32b`), `ProvenanceGraphMemory v0.6` atteint `99.4–100 %` de rétention contrôle et divise drastiquement les zombies (`3.9 %` sur Gemma 27B, `5.6 %` sur Qwen 32B, statistiquement significatif en joint ET zombies vs `RecencyRAG` sur 32B).
  3. La sur-invalidation à l'écriture sur `llama3.1:8b` (`14.4 %` ctrl) et légèrement sur `qwen2.5:14b` (`89.4 %` ctrl) prouve que l'écriture du graphe par prompt JSON est sensible au modèle, motivant le découplage vers un Parseur Neuronal de Provenance dédié (v2.0).

## EXP-V20-AUDIT-001 — Audit CPU graphe `NeuralProvenanceGraphMemory` zéro-entraînement (`sub20`, 180 essais, 2027-01-02)
- **Système** : `NeuralProvenanceGraphMemory` (`mDeBERTa-v3-base-xnli`, `sim_threshold=0.80`, `contra_threshold=0.70`, `derive_sim_threshold=0.84`, zéro appel LLM).
- **Temps CPU** : `418,8 s` (`2,33 s/essai`) sur 180 essais `sub20` (avec cache embeddings + paires).
- **Résultat diagnostique (ÉCHEC INSTRUCTIF — raison exacte du besoin d'entraînement dédié)** :
  - Arêtes moyennes par essai : **`29,88` `derived_from`** et **`20,71` `invalidates`** (explosion de fausses arêtes sur les 24 distracteurs !).
  - Règle contrôle valide `t0_ctrl` encore active : **`15/180` (`8,3 %`)** seulement (invalidée en cascade par des distracteurs sans rapport !).
  - Rappel `t2_update` dans `top_k = 4` : **`80/180` (`44,4 %`)** (pire que `SimpleRAG` `63,3 %` et `Provenance v0.6` `97,4 %`).
  - **Cause racine identifiée** : le cône anisotrope de `multilingual-e5-small` place des distracteurs d'entreprise sans rapport au-dessus de `cos_sim = 0,80–0,85`, ce qui crée un maillage dense de faux liens `derived_from` et fait propager en cascade les faux positifs NLI. **Cela explique aussi exactement la sur-invalidation de `llama3.1:8b` dans `v1.2` !**
  - **Conséquence R&D v2.0** : un modèle NLI générique zéro-entraînement ne suffit PAS. Il faut **fine-tuner un classifieur de provenance 4 classes (`none / derived_from / invalidates / partially_updates`) avec des négatifs durs d'entreprise** (paires de distracteurs et `t0_ctrl` dans la même langue/domaine) + durcir le gating d'entités/similarité avant de relancer en production.
