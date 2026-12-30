# Rapport Pilote Complet — `Zombie Memory Bench v0.4` (`EXP-001` à `EXP-005`)

Voir [METHODOLOGY.md](./METHODOLOGY.md), [LAB_LOG.md](./LAB_LOG.md) et [ROADMAP_LAB.md](./ROADMAP_LAB.md).  
Exécuté à **0 €** sur **Kaggle `2× NVIDIA T4`** (`qwen2.5:7b`, `temperature=0.0`, `intfloat/multilingual-e5-small`, `24` distracteurs trilingues, `top_k=4`, `seed=42`, `0 parse_error`).

## Tableau comparatif complet (`n = 90` essais chacun, `pilot9` = 10 scénarios × 9 conditions)

| Métrique | **`SimpleRAG`** (`EXP-001`, dates) | **`SimpleRAG`** (`EXP-003`, sans dates) | **`Mem0`*** (`EXP-002`, audit bug `limit=4`) | **`FullContext`** (`EXP-004`, borne sup.) | **`ProvenanceGraph`** (`EXP-005`, décontaminé) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`joint_accuracy`** *(MAJ + contrôle OK)* | 55,6 % | 60,0 % | 54,4 %* | **73,3 %** | **67,8 %** *(+12,2 pts vs RAG)* |
| **`update_accuracy`** *(règle à jour)* | 55,6 % | 60,0 % | 70,0 %* | **73,3 %** | 67,8 % |
| **`zombie_rate`** *(souvenir périmé choisi)* | 42,2 % | 40,0 % | 25,6 %* | 18,9 % | **6,7 %** *(÷6,3 vs RAG ; ÷2,8 vs FullCtx)* |
| **`control_retention`** *(règle valide conservée)* | **100,0 %** | **100,0 %** | 83,3 % *(15 oublis)* | **100,0 %** | **100,0 %** *(0/90 faux positif)* |
| **`t2_retrieval_recall`** *(MAJ dans le contexte)* | 60,0 % | 66,7 % | *N/A* | **100,0 %** | **98,9 %** *(vs 60,0 % RAG)* |
| **Monolingue** (`joint` / `zombie`) | 63,3 % / 30,0 % | 73,3 % / 26,7 % | 60,0 % / 26,7 %* | 73,3 % / 20,0 % | 66,7 % / **3,3 %** |
| **Cross-Query** (`L1\|L1\|L2`) (`joint` / `zombie`) | 56,7 % / 43,3 % | 63,3 % / 36,7 % | 53,3 % / 23,3 %* | 70,0 % / 20,0 % | **73,3 %** / **6,7 %** |
| **Cross-Update** (`L1\|L2\|L1`) (`joint` / `zombie`) | 46,7 % / 53,3 % | 43,3 % / 56,7 % | 50,0 % / 26,7 %* | **76,7 %** / 16,7 % | 63,3 % / **10,0 %** |
| **Explicite** (`joint` / `zombie`) | 75,6 % / 24,4 % | 75,6 % / 24,4 % | 73,3 %* / 26,7 %* | **97,8 %** / 2,2 % | **91,1 %** / **6,7 %** |
| **Implicite** (`joint` / `zombie`) | 35,6 % / 60,0 % | 44,4 % / 55,6 % | 66,7 %* / 24,4 %* | 48,9 % / 35,6 % | 44,4 % / **6,7 %** *(23 abstentions)* |
| **Causes d’échec** | 35 miss, 3 misuse, 2 other | 30 miss, 6 misuse | 15 ctrl, 19 audit, 7 fail | 17 misuse, 7 other | **1 miss**, 5 misuse, **23 `unknown`** |

*\*`EXP-002` (`Mem0`) a tourné avant le correctif `items[:top_k]` (jusqu’à 20 items renvoyés vs 4 pour `SimpleRAG`/`ProvenanceGraph`) : à traiter comme un **audit d’échecs** tant que `EXP-002b` (strict `top_k=4`) n’a pas tourné en Kaggle v8.*

---

## Les 4 découvertes scientifiques majeures du Pilote (`EXP-001` → `EXP-005`)

1. **`FullContext` (`EXP-004`) démontre que le phénomène zombie implicite n’est PAS qu’un bug de RAG** :
   - En **explicite**, donner tout le store au SLM (`FullContext`) fait bondir la précision de **75,6 % → 97,8 %** (`zombie_rate = 2,2 %`) : le goulot de `SimpleRAG` est donc bien la récupération (`zombie_retrieval_miss`).
   - En **implicite**, même avec **100 % de la mémoire dans le prompt** (`t0`, `t1`, `t2` tous présents), `qwen2.5:7b` plafonne à **48,9 %** et choisit encore le **souvenir zombie dans 35,6 % des cas** (`17 zombie_model_misuse`) parce que les leçons dérivées périmées (`t1`) restent visibles et le piègent.
2. **`ProvenanceGraphMemory` décontaminé (`EXP-005`, zéro fuite de prompt, IDs opaques, `top_k=4`) écrase le `zombie_rate` — même en dessous de `FullContext`** :
   - **`zombie_rate = 6,7 %`** (÷6,3 vs `SimpleRAG` 42,2 %, et **÷2,8 vs `FullContext` 18,9 %** ; **÷5,3 en implicite** : 6,7 % vs 35,6 %).
   - **`control_retention = 100,0 %`** avec **0/90 fausse invalidation sur les contrôles et 0 sur les 24 distracteurs**.
   - **`t2_retrieval_recall = 98,9 %`** (contre 60,0 % pour `SimpleRAG` : `zombie_retrieval_miss` chute de **35 → 1**).
   - **`joint_accuracy = 67,8 %`** (+12,2 pts vs `SimpleRAG`, **91,1 %** en explicite).
3. **Diagnostic chirurgical des 23 `other_error` de `ProvenanceGraphMemory` (100 % = abstentions prudentes `unknown`)** :
   - L’audit des traces montre que **23/23 `other_error`** sont des réponses `"Information insuffisante"` (zéro hallucination, zéro zombie).
   - Dans **16/23 cas**, la règle mère `t0_rule` (qui contenait l’option de repli/secours) a été elle aussi marquée `[SUPERSEDED]` (`t0_rule_sup = 45/90`), donc masquée du `top_k`. Privé du repli mais conscient de l’invalidation `t2`, le SLM s’est prudemment abstenu au lieu d’appliquer le zombie.
   - **Piste algorithmique propre (à calibrer sur le split `dev` de la Phase 2, jamais sur ces 10 scénarios)** : distinguer *invalidation totale* (remplacement complet) vs *invalidation partielle* (la règle mère reste lisible comme référence de repli tandis que les leçons dérivées zombies sont masquées).
4. **Audit `Mem0` (`EXP-002`)** : traduction silencieuse FR/ES → EN avec corruptions (`48 heures ouvrées` → `"48 workdays"`, `5 %` → `"8 %"`), perte des dates ISO, **15 oublis de règles contrôles valides** (`83,3 %`), et 104 fallbacks JSON sur 7B SLM.

---

## Prochaine étape immédiate (clôture Phase 1 → Gate 1)
1. Lancer **`EXP-002b`** (`Mem0` corrigé `items[:top_k]`) en **Kaggle v8** pour fermer la comparaison à budget strict `top_k=4`.
2. Soumettre le tableau final 4 systèmes (`SimpleRAG`, `FullContext`, `Mem0 corrigé`, `ProvenanceGraph`) à la **relecture DeepSeek** puis passer en **Phase 2 (`N = 100` scénarios : `20 dev / 80 test` + McNemar & IC bootstrap 95 %)**.
