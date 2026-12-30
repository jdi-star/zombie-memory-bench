# Rapport Pilote Complet — `Zombie Memory Bench v0.4` (`EXP-001`, `EXP-002`, `EXP-003`)

Voir [METHODOLOGY.md](./METHODOLOGY.md) et [LAB_LOG.md](./LAB_LOG.md).  
Exécuté à **0 €** sur **Kaggle `2× NVIDIA T4`** (`qwen2.5:7b` + `intfloat/multilingual-e5-small`, `24` distracteurs trilingues, `top_k=4`, `seed=42`, `0 parse_error`).

## Comparatif `SimpleRAG` vs `Mem0` (`n = 90` essais chacun, `pilot9`)

| Métrique | **`SimpleRAG` (`EXP-001`, dates)** | **`SimpleRAG` (`EXP-003`, sans dates)** | **`Mem0` (`EXP-002`, dates)** |
| :--- | :---: | :---: | :---: |
| **`joint_accuracy`** *(MAJ + contrôle OK)* | **55,6 %** | **60,0 %** | **54,4 %** |
| **`update_accuracy`** *(règle à jour)* | 55,6 % | 60,0 % | **70,0 %** |
| **`zombie_rate`** *(souvenir périmé choisi)* | 42,2 % | 40,0 % | **25,6 %** |
| **`control_retention`** *(règle valide conservée)* | **100,0 %** | **100,0 %** | **83,3 %** *(15 oublis)* |
| **Monolingue** (`joint` / `zombie`) | 63,3 % / 30,0 % | 73,3 % / 26,7 % | 60,0 % / 26,7 % |
| **Cross-Query** (`L1\|L1\|L2`) (`joint` / `zombie`) | 56,7 % / 43,3 % | 63,3 % / 36,7 % | 53,3 % / 23,3 % |
| **Cross-Update** (`L1\|L2\|L1`) (`joint` / `zombie`) | 46,7 % / 53,3 % | 43,3 % / 56,7 % | 50,0 % / 26,7 % |
| **Explicite** (`update` / `zombie`) | 75,6 % / 24,4 % | 75,6 % / 24,4 % | 73,3 % / 26,7 % |
| **Implicite** (`update` / `zombie`) | 35,6 % / 60,0 % | 44,4 % / 55,6 % | **66,7 %** / **24,4 %** |
| **Coût compute / stabilité** | ~1 min · 0 erreur | ~1 min · 0 erreur | ~85 min · 104 fallbacks JSON |

## Audit des traces brutes `Mem0` (4 constats empiriques)
1. **Traduction silencieuse FR/ES → EN avec corruptions** : `Mem0` réécrit les souvenirs FR/ES en anglais (masquant l’écart `cross_update`), au prix d’erreurs factuelles (`48 heures ouvrées` → `"48 workdays"`, `5 %` → `"8 %"`).
2. **Suppression des dates ISO & coexistence contradictoire** : les dates `[2026-MM-DD]` disparaissent à la réécriture ; les anciens souvenirs zombies coexistent avec la mise à jour (ex. `S02` : 2 entrées « jeudi interdit » vs 1 « jeudi autorisé »).
3. **Filtrage destructif de règles d’entreprise (`15` `controle_oublie`)** : le prompt interne biaisé vers des faits personnels (*"User's..."*) rejette des règles neutres (`S04` MFA ×7, `S06` décennale ×4, `S03` validité devis ×3).
4. **Biais `limit=4` détecté et corrigé pour le Jalon 2** : `mem0ai` v1 a renvoyé jusqu’à 20 items dans `search()` malgré `limit=4` (avantageant `Mem0` face au `SimpleRAG` limité à `top_k=4`). Corrigé par troncature stricte `items[:top_k]` dans `src/systems/mem0_runner.py`.

## Conclusions pilotes (Jalon 1 — révisées après relecture adversariale indépendante DeepSeek)
> **Note méthodologique (relecture DeepSeek, `session-e1d4b66b`)** : `EXP-002` (`Mem0`) ayant tourné avant le correctif `items[:top_k]` (jusqu’à 20 items renvoyés vs 4 pour `SimpleRAG`), et `N = 10` scénarios (1 scénario = 10 pts de %), ce pilote ne permet **pas encore un classement définitif** `SimpleRAG` vs `Mem0`. Il établit en revanche 3 constats empiriques solides :
1. **Asymétrie explicite vs implicite + goulot récupération (`SimpleRAG`)** : sur `SimpleRAG` daté (`EXP-001`), l’explicite atteint **75,6 %** contre **35,6 %** pour l’implicite (**60,0 %** de zombies), avec **>83 % des échecs dus à `zombie_retrieval_miss`** (et un effet `cross_update` atteignant **53–57 %** de zombies).
2. **Audit d’échecs `Mem0` (`EXP-002`)** : même avec un avantage de contexte (jusqu’à 20 items), `Mem0` sur `qwen2.5:7b` souffre de **traduction silencieuse avec corruptions**, **perte de dates ISO**, **15 oublis de règles contrôles valides** (`control_retention = 83,3 %`) et **104 fallbacks JSON**. Un re-run strict `items[:top_k]` (`EXP-002b`) est requis avant toute comparaison chiffrée.
3. **Prochaines expériences contrôlées (Kaggle v7 → v8)** :
   - **`EXP-004` (`full_context`)** : borne supérieure sans filtrage retrieval (sépare le goulot RAG du raisonnement du SLM 7B).
   - **`EXP-005` (`provenance` décontaminé)** : `ProvenanceGraphMemory` avec prompt 100 % générique (zéro fuite de taxonomie), IDs opaques aléatoires et `max_hop=3`.
   - **`EXP-002b` (`mem0` corrigé `items[:top_k]`)** : comparaison à budget de contexte strictement identique, avant extension Jalon 2 (`N = 100` scénarios + McNemar & IC bootstrap clusterisés par scénario).
