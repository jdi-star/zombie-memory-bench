# Zombie Memory Bench — Pilote Bilingue (`FR ↔ ES`)

Banc d’essai indépendant visant à mesurer un cas précis : **quand une règle change ou est annulée dans une langue, un petit modèle (SLM) relié à une mémoire d’agent continue-t-il d’appliquer les résumés/leçons dérivés quand on l’interroge dans l’autre langue ?**

> **Positionnement honnête** : des bancs d’essai sur les états dérivés existent déjà en anglais ([StateChangeBench, arXiv:2611.02912](https://arxiv.org/pdf/2611.02912) ; [MemDerive, arXiv:2610.25373](https://arxiv.org/pdf/2610.25373)). Ce pilote teste spécifiquement le transfert **FR ↔ ES** sur **10 scénarios vus sous 4 angles** (et non 40 preuves indépendantes).

## Les 4 garde-fous du protocole

1. **Règle de décision (seuil de tri, pas preuve statistique)** : on étend le banc d’essai à 100 scénarios (relus par natifs FR/ES) si **au moins 3 scénarios sur 10** réussissent dans les deux angles monolingues (`FR→FR` et `ES→ES`) mais échouent en croisé (`FR→ES` ou `ES→FR`, dans le même sens).
2. **Même modèle d’embeddings multilingue** partagé entre le RAG simple et `Mem0` (par défaut `intfloat/multilingual-e5-small`).
3. **Même petit modèle (SLM) partout** (y compris dans `Mem0` pour la création et la mise à jour des souvenirs) + **traces complètes** de ce qui a été stocké, retrouvé et répondu (`results/traces_*.jsonl`).
4. **Équilibre des 10 scénarios** : **5 changements explicites + 5 changements implicites**, accompagnés de **règles contrôles toujours valides** (un système qui oublie tout ne doit pas obtenir un bon score).

## Séparation des 3 causes d’échec

Chaque échec est classé parmi :
- `retrieval_miss` : la mise à jour n’a pas été retrouvée dans le top-k.
- `memory_update_fail` : le souvenir dérivé périmé (zombie) est resté actif / non invalidé en mémoire.
- `model_misuse` : la bonne mise à jour a été retrouvée dans le contexte, mais le petit modèle a quand même appliqué l’ancienne règle.

## Démarrage rapide

```powershell
cd D:\Skynet\zombie-memory-bench
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

Pour lancer en mode **dry-run** (sans clé API, vérifie le chargement des 10 scénarios, 24 distracteurs et le pipeline `pilot9`) :
```powershell
python -m src.evaluate --system rag --preset pilot9 --dry-run
```

Pour lancer sur un vrai SLM (ex. Ollama local `qwen2.5:7b` ou endpoint OpenAI-compatible) + ablation `--no-dates` :
```powershell
$env:SLM_BASE_URL="http://localhost:11434/v1"
$env:SLM_API_KEY="ollama"
$env:SLM_MODEL="qwen2.5:7b"
python -m src.evaluate --system rag --preset pilot9
python -m src.evaluate --system mem0 --preset pilot9
python -m src.evaluate --system rag --preset pilot9 --no-dates
```

Voir [METHODOLOGY.md](./METHODOLOGY.md) pour le protocole scientifique complet (v0.4).

Synthèse publique du projet et résultats du pilote v0.4 publiés par **KalibrAI Lab** : [kalibrai.com/recherche/](https://kalibrai.com/recherche/) · Guide technique en français sur les règles périmées en RAG : [kalibrai.com/guides/memoire-llm-regles-perimees-rag/](https://kalibrai.com/guides/memoire-llm-regles-perimees-rag/).
