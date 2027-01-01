# Feuille de Route Persistante & Cible d’Arrivée — `Zombie Memory Bench`

> **Document maître du laboratoire** — À relire au début de chaque session pour garder le cap sans jamais se disperser.  
> **Budget infra** : **0 €** (100 % exécuté sur Kaggle `2× NVIDIA T4` gratuits, 30 h/semaine).  
> **Discipline** : pré-enregistrement avant chaque run, journal `LAB_LOG.md` honnête (succès + échecs), relecture adversariale par un modèle indépendant (**DeepSeek**) à chaque jalon.

---

## 1. LA CIBLE D’ARRIVÉE (NORTH STAR) — Ce qu’on veut livrer au bout

Nous ne construisons pas « un chatbot de plus » ni une promesse marketing.  
**Notre cible d’arrivée exacte tient en 4 actifs concrets, vérifiables et durables :**

1. **Un papier scientifique publiable sur arXiv** (format ACL/EMNLP, reproductible en 1 clic) qui répond rigoureusement à une question claire :
   > *« Dans les agents équipés de petits modèles locaux (SLM 3B–8B), que se passe-t-il quand une règle métier change dans une langue (`EN / FR / ES`) alors que la mémoire contient des leçons dérivées dans une autre langue — et comment éliminer ces souvenirs zombies sans détruire les règles valides ? »*
2. **Un benchmark open-source de référence (`Zombie Memory Bench v1.0`)** : `N = 100` scénarios trilingues (`EN / FR / ES`), 50 explicites + 50 implicites, contrôles positifs, distracteurs réalistes, statistiques appariées (**McNemar + IC bootstrap 95 % clusterisés par scénario**), hébergé sur GitHub (`jdi-star/zombie-memory-bench`).
3. **Une méthode open-source propre et généralisable (`ProvenanceGraphMemory`)** : une couche mémoire légère (stockage immuable sans perte + graphe de provenance/dépendances + *Zombie-Pointer Redirection*) qui bat `SimpleRAG` et `Mem0` **à budget de contexte et coût strictement comparables**, avec **~100 % de rétention des règles valides**.
4. **Un levier de crédibilité & d’opportunités réelles** :
   - Série technique factuelle sur **X (`@Thejuandia`)** et **LinkedIn** (100 % appuyée sur des graphes, des traces JSONL et le lien arXiv).
   - Base technique crédible pour candidater à **Station F / Bpifrance (BFT)** ou proposer un pilote B2B de gouvernance mémoire pour PME/ETI.

---

## 2. Règles anti-dérive (Comment on évite de se perdre)

- **Une seule phase active à la fois** : on ne commence jamais le Jalon `N+1` tant que la **Porte de validation (Gate)** du Jalon `N` n’est pas cochée.
- **Zéro fuite / zéro triche** : aucun exemple issu des scénarios dans les prompts système ; mêmes budgets `top_k` et même SLM pour tous les systèmes comparés ; IDs opaques.
- **Critère d’arrêt / pivot honnête** :
  - Si `ProvenanceGraphMemory` décontaminé ne bat pas `SimpleRAG` et `Mem0` corrigé sur le `joint_accuracy` (ou détruit la `control_retention`), **on ne truque rien** : on analyse pourquoi, on améliore l’algorithme sur un jeu `dev` séparé, ou on publie le **benchmark + audit d’échecs** (déjà publiable en soi).

---

## 3. Méthodologie Étape par Étape — État Réel (`2026-12-30`)

### Phase 0 — Infra Labo 0 € & Banc v0.4 `[TERMINÉ]`
- [x] Repo GitHub public `jdi-star/zombie-memory-bench` + schéma Pydantic strict + 7 tests unitaires.
- [x] Compte Kaggle vérifié (`jeandi`, 2× NVIDIA T4 gratuits) + notebook reproductible `notebooks/run_kaggle.ipynb`.
- [x] **`EXP-000`** : Sanity check Ollama `qwen2.5:7b` + `intfloat/multilingual-e5-small` (0 €).

---

### Phase 1 — Pilote de Diagnostic (`N = 10` scénarios, `pilot9` = 90 essais) `[TERMINÉ — GATE 1 VALIDÉE]`
*Objectif : mesurer les modes d’échec réels, séparer goulot retrieval vs raisonnement SLM, et tester notre prototype décontaminé.*

- [x] **`EXP-001`** (`SimpleRAG`, dates ISO) : `joint=55.6%`, `zombie=42.2%`, `control=100%`, explicite `75.6%` vs implicite `35.6%`, >83 % `zombie_retrieval_miss`.
- [x] **`EXP-003`** (`SimpleRAG`, `--no-dates`) : `joint=60.0%`, `zombie=40.0%`, `control=100%`, seuil de tri `≥ 3/10` déclenché (`es|fr|es` & `fr|en|fr`).
- [x] **`EXP-002`** (`Mem0`, audit initial) : détection du bug `limit=4` + traduction silencieuse avec corruptions + 104 fallbacks JSON.
- [x] **Relecture adversariale indépendante #1 (DeepSeek)** : a détecté la fuite de prompt dans `provenance_graph.py`, le besoin d’une baseline `full_context` et l’obligation de relancer `Mem0` corrigé.
- [x] **`EXP-004` (`full_context`) + `EXP-005` (`ProvenanceGraphMemory` décontaminé)** — **TERMINÉ sur Kaggle v7** (`FullContext` : `joint=73.3%`, `zombie=18.9%`, implicite `zombie=35.6%` ; `ProvenanceGraph` : `joint=67.8%`, `zombie=6.7%`, `control=100%`, `t2_recall=98.9%`, 23 abstentions prudentes `unknown` dont 16 dues à `t0_rule` masqué).
- [x] **`EXP-002b` (`Mem0` corrigé `items[:top_k]`)** — **TERMINÉ sur Kaggle v9** (`joint=42.2%`, `zombie=45.6%`, `control=86.7%` ; battu par `ProvenanceGraph` : **+25,6 pts joint `p=0.00082`**, **-38,9 pts zombie `35 vs 0, p<1e-10`**).
- [x] **Porte de validation Phase 1 (Gate 1)** : tableau comparatif équitable des 4 systèmes à budget strict `top_k=4` + McNemar & IC bootstrap 95 % publiés dans `PILOT_REPORT.md`.

---

### Phase 2 — Passage à l’Échelle Scientifique (`N = 100` scénarios) `[TERMINÉ — GATE 2 VALIDÉE]`
*Objectif : passer d’un pilote diagnostique à une preuve statistiquement publiable sur arXiv.*

- [x] Créer `src/stats.py` (permutation niveau scénario `N=80` + McNemar + IC bootstrap 95 % clusterisés) et `scripts/validate_dataset.py` (anti-fuite).
- [x] Construire **`data/scenarios_v1_dev.json` (`20/20`)** + **`data/distractors_v1.json` (`100/100`)**.
- [x] Construire **`data/scenarios_v1_test.json` (`80/80` validés, 0 erreur, 0 fuite implicite, 5 domaines équilibrés)**.
- [x] Implémenter & calibrer **`ProvenanceGraphMemory v0.6`** sur `dev (N = 20, 180 essais)` : **`joint = 85,6 %`** vs `65,0 %` `SimpleRAG` (**`p = 2e-06`**).
- [x] Pré-enregistrer le protocole (`v1.0-prereg`) et **figer la méthode (`v1.0-frozen-method`)** avant toute exécution sur `test (80)`.
- [x] **Exécution finale `v1.1-clean` (`bal9` équilibré 3 EN / 3 FR / 3 ES, zéro fuite QCM, `N = 80, n = 720`) TERMINÉE** (Kaggle v15 & v16, 0 €) :
  - `NoMemory` : **`5,0 %` joint (`0,28 %` implicite)** → prouve zéro fuite QCM.
  - `SimpleRAG` (`top_k=4`) : `53,3 %` joint / `40,6 %` zombie (`cross_update` : **35,4 % / 59,6 %** ; `implicite` : **36,4 % / 57,2 %**).
  - `RecencyRAG` calibré `dev` (`w=0.05`, `top_k=4`) : `66,7 %` joint / `23,8 %` zombie / `98,8 %` contrôle.
  - `ProvenanceGraph v0.6` (`top_k=4`, figé) : **`71,7 %` joint (+18,3 pts vs RAG `p=0.0001`, +5,0 pts vs Recency `p=0.073`)** / **`14,6 %` zombie (-26,0 pts vs RAG `p=0.0001`, -9,2 pts vs Recency `p=0.0005`)** / **`98,8 %` contrôle** (`cross_update` : **69,6 % / 19,2 %** ; `implicite` : **66,1 % / 13,1 %**).
  - `FullContext` (plafond 28 items, 7× contexte) : `79,7 %` joint / `10,4 %` zombie / `99,7 %` contrôle.
- [x] **Porte de validation Phase 2 (Gate 2)** : tous les correctifs P0/P1 de l’audit Codex Astra (`v1.1-clean`, `NoMemory`, `bal9`, `RecencyRAG` calibré `dev`, `retrieved_controle`, `LICENSE` MIT, citations exactes) exécutés et tagués `v1.1-paper-final`.
- [ ] *Optionnel ACL/EMNLP* : 2e SLM (`3B–4B` ou `14B`), ablations leave-one-out (`redirection` / `banner` / `root preservation`), stress test `100` distracteurs.

---

### Phase 3 — Rédaction arXiv, Open-Source & Diffusion `[EN COURS — 60 %]`
*Objectif : publier, rendre tout reproductible en 1 clic, et capitaliser publiquement.*

- [x] Rédiger le **preprint arXiv** complet en LaTeX ([paper/main.tex](./paper/main.tex) — *« Provenance, Not Recency: Structural Supersession Filtering Cuts Stale-Fact Reuse by 31 Points Under a Fixed Context Budget »*).
- [ ] Compiler le PDF (`paper/main.pdf`, Overleaf ou LaTeX local) + vérifier les citations exactes (`StateChangeBench`, `MemDerive`, `Mem0`, `Doc-to-LoRA`) avant dépôt arXiv.
- [ ] Publier la **release GitHub `v1.0`** (MIT) : code, 100 scénarios, traces JSONL, notebook Kaggle 1-clic.
- [ ] Déployer une **démo gratuite** sur **Hugging Face ZeroGPU**.
- [ ] Lancer la **série technique sur X (`@Thejuandia`, ES) et LinkedIn (FR)** basée uniquement sur les vrais graphes et le lien arXiv.

---

### Phase 4 — Valorisation Économique (Seulement après Phase 3) `[À FAIRE]`
- [ ] Réévaluer les candidatures **Station F** / **Bpifrance (BFT)** avec le papier arXiv + le repo + la traction `@Thejuandia` en main.
- [ ] Proposer un pilote B2B ciblé (gouvernance mémoire & audit d’obsolescence sur documents métier multilingues) à partir du moteur éprouvé.
