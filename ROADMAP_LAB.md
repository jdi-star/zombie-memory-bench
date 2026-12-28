# Stratégie & Feuille de Route — Structure de Recherche (`Zombie Memory Bench`)

> **Mode de fonctionnement** : mini-laboratoire de recherche appliquée (rigueur scientifique, pré-enregistrement des hypothèses, journal d’expériences versionné, 0 € d’infrastructure GPU grâce aux plateformes gratuites, publication arXiv + code open-source).

---

## 1. Les 5 règles de fonctionnement de notre structure de recherche

1. **Pré-enregistrement avant chaque expérience** : on écrit l’hypothèse, le protocole et le critère de succès *avant* de lancer un run (zéro ajustement opportuniste après avoir vu les résultats).
2. **Journal de labo obligatoire (`LAB_LOG.md`)** : chaque expérience reçoit un identifiant (`EXP-001`, `EXP-002`…), son commit Git, sa graine (`seed=42`), les modèles exacts, la plateforme GPU, et ses chiffres bruts — **y compris les échecs**.
3. **Reproductibilité 1-clic hors PC portable** : tout s’exécute sur **GPU cloud gratuit** (Kaggle / Colab) depuis un repo GitHub propre ; ton PC portable sert uniquement à concevoir, relire les traces et rédiger.
4. **Revue adversariale systématique à chaque jalon** : aucun passage au jalon suivant sans critique dure des biais et des limites.
5. **Communication X / LinkedIn uniquement sur preuves** : on ne publie jamais une promesse avant d’avoir les traces JSONL correspondantes dans `LAB_LOG.md`.

---

## 2. Infrastructure GPU Gratuite (0 € — vérifiée 2026)

Ton PC portable n’a pas de GPU NVIDIA (`nvidia-smi` absent) : **on déporte 100 % des modèles et embeddings sur des GPU gratuits** :

| Plateforme | Matériel gratuit | Quota gratuit | Rôle exact dans notre labo |
| :--- | :--- | :--- | :--- |
| **Kaggle Notebooks** *(principal)* | **2× NVIDIA T4 (32 Go VRAM total)** | **~30 h / semaine** (sessions jusqu’à 12 h, mode arrière-plan *Save & Run All*) | **Moteur principal** : exécution complète de `SimpleRAG`, `Mem0`, `multilingual-e5-small` et d’un SLM 7B/8B (`Qwen2.5-7B-Instruct` 4-bit / vLLM). Requiert vérification SMS. |
| **Google Colab** | **1× NVIDIA T4 (16 Go VRAM)** | Variable selon demande (timeout ~90 min inactif) | **Débogage rapide** : tests courts sur 1 ou 2 scénarios avant de lancer un batch sur Kaggle. |
| **Lightning AI Studios** | **T4 (crédits gratuits mensuels)** | ~15–22 h / mois, disque persistant | **Backup / IDE cloud** si besoin d’un terminal Linux persistant pour développer un module. |
| **Hugging Face ZeroGPU** | **RTX Pro 6000 Blackwell** (serverless) | ~5 min GPU actives/jour, jusqu’à 2 Spaces gratuits | **Vitrine finale (Jalon 4)** : héberger gratuitement la démo publique du banc d’essai / parseur. |

---

## 3. Feuille de Route Scientifique (8 Semaines → Preprint arXiv)

### Jalon 0 — Semaine 1 : Mise en place du Labo & Infra GPU Gratuite
* **Objectif** : rendre le pipeline 100 % exécutable en 1 clic sur **Kaggle (2×T4)** à **0 €**.
* **Tâches** :
  - [ ] Activer/vérifier le compte **Kaggle** (téléphone SMS) pour débloquer les 30 h/semaine de 2×T4.
  - [ ] Pousser `D:\Skynet\zombie-memory-bench` sur un repo **GitHub** (privé pendant le pilote, public à la publication).
  - [ ] Créer le notebook unique reproductible `notebooks/run_kaggle.ipynb` (clone du repo → lancement d’un SLM 7B local sur GPU T4 via `vLLM` ou `Ollama` → exécution de `evaluate.py` → export des `results/*.jsonl` et `summary_*.json`).
  - [ ] Exécuter **`EXP-000`** (sanity check : 1 scénario × 1 angle sur Kaggle T4 pour vérifier 0 crash et temps d’exécution).
* **Critère de passage** : `EXP-000` tourne de bout en bout sur Kaggle à 0 €.

---

### Jalon 1 — Semaine 2 : Expériences Pilotes (`N = 10` scénarios, `preset = pilot9`)
* **Objectif** : obtenir les **premiers vrais chiffres** et appliquer notre **règle de tri (`≥ 3/10`)**.
* **Expériences planifiées** :
  - [ ] **`EXP-001`** : `SimpleRAG` (`intfloat/multilingual-e5-small`, `24` distracteurs, `top_k=4`, dates ISO, `Qwen2.5-7B-Instruct`) sur `pilot9` (90 runs).
  - [ ] **`EXP-002`** : `Mem0` (même embedder, même SLM `Qwen2.5-7B-Instruct`, mêmes 24 distracteurs) sur `pilot9` (90 runs).
  - [ ] **`EXP-003`** : Ablation `--no-dates` sur `SimpleRAG` et `Mem0` + **audit manuel complet** des traces `zombie_mem0_audit_required`.
* **Porte de décision (Go / Pivot)** :
  * **GO vers Jalon 2** si **≥ 3/10 scénarios** passent en monolingue mais échouent dans le même sens croisé (`cross_query` ou `cross_update`), **ou** si un écart massif et reproductible apparaît sur les changements implicites translingues.
  * **PIVOT / STOP** si les systèmes existants résolvent déjà proprement le problème : on publie quand même les résultats pilotes honnêtes et on choisit un vrai verrou non résolu sans avoir perdu 2 mois.

---

### Jalon 2 — Semaines 3 à 4 : Passage à l’échelle scientifique (`N = 100` scénarios)
* **Objectif** : passer d’un pilote de tri à un **vrai jeu de données publiable sur arXiv**.
* **Tâches** :
  - [ ] Étendre `scenarios.json` de 10 à **100 scénarios** (50 explicites + 50 implicites) et `distractors.json` à **100 distracteurs**, couvrant 5 domaines (contrats/BTP, RH, IT, finance, logistique/conformité).
  - [ ] Faire relire la parité linguistique **EN / FR / ES** par des locuteurs natifs (ou double relecture humaine croisée tracée).
  - [ ] Élargir la matrice expérimentale sur Kaggle (0 €) :
    * **Systèmes mémoire (3)** : `SimpleRAG`, `Mem0`, + **1 système graphe** (`Zep / Graphiti` ou baseline graphe locale).
    * **Modèles SLM (2)** : comparer un petit modèle 3B–4B vs un 7B–8B (ex. `Qwen2.5-3B` vs `Qwen2.5-7B` ou `Qwen3-4B` vs `Qwen3-8B`).
  - [ ] Calculer les **tests statistiques** : test de **McNemar** (apparié par scénario entre monolingue et translingue) + **intervalles de confiance bootstrap 95 %**.

---

### Jalon 3 — Semaines 5 à 6 : La Contribution Technique (Résoudre le problème mesuré)
* **Objectif** : ne pas se limiter à un constat, mais proposer une **méthode reproductible qui réduit drastiquement le `zombie_rate`**.
* **Tâches** :
  - [ ] Implémenter une baseline de **Parseur de Provenance & Dépendances Canoniques Inter-Langues** : chaque fait/règle/leçon est enregistré avec son `doc_id`, sa date, son entité/règle canonique indépendante de la langue et ses liens de dépendance (`derived_from`), avec invalidation en cascade lors d’une mise à jour en `L1` ou `L2`.
  - [ ] Évaluer cette méthode sur **exactement les mêmes 100 scénarios** (`EXP-010`) et mesurer le gain réel (vs `SimpleRAG`, `Mem0`, graphe) + le coût en latence/tokens.

---

### Jalon 4 — Semaines 7 à 8 : Publication arXiv, Open-Source & Rayonnement
* **Objectif** : transformer le travail de labo en **actif scientifique durable et crédibilité publique**.
* **Livrables** :
  - [ ] **Preprint arXiv** (format LaTeX ACL/EMNLP propre : Abstract, Introduction, Related Work citant `StateChangeBench` & `MemDerive`, Protocol, Results avec p-values/IC95, Error Analysis, Proposed Method, Threats to Validity & Limitations).
  - [ ] **Repo GitHub public** (licence MIT : code, 100 scénarios, traces, notebook Kaggle 1-clic).
  - [ ] **Démo interactive** sur **Hugging Face ZeroGPU** (0 €).
  - [ ] **Série technique vérifiée** sur **X (`@Thejuandia`, ES)** et **LinkedIn (FR)** — uniquement appuyée sur les vrais graphiques et liens du papier.
  - [ ] *Seulement après ce jalon* : réévaluation des débouchés business (pilotes B2B, Station F, Bpifrance) avec un papier arXiv + repo en main.
