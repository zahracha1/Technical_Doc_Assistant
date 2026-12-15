#  Technical Doc Assistant — Assistant documentaire RAG

Assistant de question-réponse fondé sur le **Retrieval-Augmented Generation (RAG)** : il répond en langage naturel à des questions sur de la documentation technique (**FastAPI**, **exceptions Python**, **OpenAPI**) en s'appuyant *uniquement* sur les passages retrouvés dans le corpus, et indique les sources utilisées.

> Projet réalisé par **Zahra charana** 

---

## Sommaire

1. [Fonctionnalités](#1-fonctionnalités)
2. [Architecture du pipeline RAG](#2-architecture-du-pipeline-rag)
3. [Structure du dépôt](#3-structure-du-dépôt)
4. [Corpus documentaire](#4-corpus-documentaire)
5. [Installation](#5-installation)
6. [Utilisation](#6-utilisation)
7. [Paramètres du système](#7-paramètres-du-système)
8. [Évaluation et résultats](#8-évaluation-et-résultats)
9. [Limites connues](#9-limites-connues)
10. [Dépannage](#10-dépannage)
11. [Reproductibilité, licences et usage de l'IA](#11-reproductibilité-licences-et-usage-de-lia)

---

## 1. Fonctionnalités

- **Pipeline RAG complet** : chargement -> parsing -> chunking -> embeddings -> indexation FAISS -> retrieval -> construction du prompt -> génération avec un LLM local. 
- **Corpus multi-formats** : Markdown, HTML, OpenAPI (YAML/JSON) et PDF .
- **Interface Streamlit** : saisie de la question, réponse générée, onglet des **chunks récupérés** (identifiant, format, source, score de similarité) et onglet **debug** (contexte et prompt envoyés au LLM).
- **Plusieurs méthodes de retrieval comparables** : sémantique (FAISS), BM25, TF-IDF, hybride (RRF pondéré), sémantique + cross-encoder.
- **Règle d'abstention** : le prompt impose au LLM de répondre « Je ne trouve pas suffisamment d'informations dans la documentation fournie » lorsque le contexte ne permet pas de répondre.
- **Banc d'évaluation reproductible** : 30 questions annotées, 2 160 jugements de pertinence, métriques MRR / P@k / nDCG@k / Recall@k, analyse d'erreurs.
- **100 % local** : embeddings et LLM tournent sur la machine (Ollama), aucune clé API n'est nécessaire.

---

## 2. Architecture du pipeline RAG

```
 data/raw/*.md|html|yaml|pdf
        │  1. Loading            document_processor.py
        │  2. Parsing            markdown/html/openapi/pdf_loader.py  +  text_cleaner.py
 data/processed/documents.json
        │  3. Chunking + metadata  chunking.py / process_chunks.py
        
 data/processed/chunks.json   (72 chunks)
        │  4. Embeddings (multi-qa-MiniLM-L6-cos-v1, 384 dim)
        │  5. Indexation FAISS (IndexFlatIP)         semantic_retriever.py
 Question --> 6. Retrieval top-k (similarité cosinus)
        │  7. Context augmentation  context_builder.py + prompt_builder.py
        │  8. Génération (Ollama · qwen3:1.7b)        rag_pipeline.py / app.py
 Réponse + sources [SOURCE: chunk_id]
```

### Où se trouve chaque étape dans le code

| # | Étape | Fichier | Fonction / classe |
|---|---|---|---|
| 1 | Loading | `src/ingestion/document_processor.py` | `process_documents()` |
| 2 | Parsing | `src/ingestion/markdown_loader.py` · `html_loader.py` · `openapi_loader.py` · `pdf_loader.py` | `load_markdown()` · `load_html()` (BeautifulSoup) · `load_openapi()` (PyYAML) · `load_pdf()` (PyMuPDF) |
| 2 | Preprocessing | `src/preprocessing/text_cleaner.py` | `clean_text()` |
| 3 | Chunking & métadonnées | `src/preprocessing/chunking.py` · `process_chunks.py` | `split_into_chunks()` · `process_chunks()` |
| 4 | Embeddings | `src/retrieval/semantic_retriever.py` | `SemanticRetriever.__init__()` (`model.encode`) |
| 5 | Indexing & stockage | `src/retrieval/semantic_retriever.py` | `faiss.IndexFlatIP` + `index.add()` |
| 6 | Retrieval | `src/retrieval/semantic_retriever.py` | `SemanticRetriever.search()` |
| 7 | Context augmentation | `src/rag/context_builder.py` · `src/rag/prompt_builder.py` | `build_context()` · `build_prompt()` |
| 8 | Génération | `src/rag/rag_pipeline.py` · `app/app.py` | `RAGPipeline.ask()` · `call_ollama()` |

### Choix techniques

| Composant | Choix | Justification |
|---|---|---|
| Parsing | BeautifulSoup4, PyYAML, PyMuPDF, `pathlib` | Un chargeur par format, sortie commune (`document_id`, `title`, `source`, `format`, `content`, `metadata`) |
| Chunking | Découpage par paragraphes, 2 000 caractères, chevauchement 300 | Conserve les unités logiques de la documentation ; implémentation maison pour maîtriser les métadonnées |
| Embeddings | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` (384 dim) | Entraîné sur des paires question -> passage, adapté au RAG ; même taille que `all-MiniLM-L6-v2` |
| Vector store | FAISS `IndexFlatIP` | Recherche exacte, adaptée à un corpus de 72 vecteurs ; vecteurs normalisés -> produit scalaire = similarité cosinus |
| LLM | Ollama · `qwen3:1.7b` | Local, gratuit, sans clé API, fonctionne hors ligne |
| Interface | Streamlit | Prototypage rapide d'une interface de démonstration |

---

## 3. Structure du dépôt

```
technical-doc-assistant/
├── app/
│   └── app.py                       # Interface Streamlit
├── data/
│   ├── raw/                         # Corpus source (md, html, yaml)
│   ├── processed/                   # documents.json, chunks.json (générés)
│   ├── evaluation/                  # questions, jugements de pertinence, réponses de référence
│   └── source_catalog.csv           # Provenance des documents
├── src/
│   ├── ingestion/                   # Loading + parsing (par format)
│   ├── preprocessing/               # Nettoyage + chunking
│   ├── retrieval/                   # semantic, bm25, tfidf, hybrid, cross_encoder_reranker, query_expander
│   ├── rag/                         # context_builder, prompt_builder, rag_pipeline
│   └── evaluation/                  # metrics, run_evaluation, validate_judgments
├── results/                         # Sorties CSV / JSON / rapports d'analyse
├── tune_alpha.py                    # Balayage du poids alpha du retriever hybride
├── evaluate_all.py                  # Comparaison de plusieurs configurations de retrieval
├── run_rag_evaluation.py            # Génération RAG sur les 30 questions
├── error_analysis.py                # Rapport d'analyse d'erreurs
├── analyze_*.py · inspect_*.py      # Scripts d'analyse et d'inspection
├── requirements.txt
└── README.md
```

---

## 4. Corpus documentaire

9 documents, 72 chunks. Provenance détaillée dans [`data/source_catalog.csv`](data/source_catalog.csv).

| Document | Format | Chunks | Source |
|---|---|---|---|
| FastAPI - `index.md` | Markdown | 17 | https://github.com/fastapi/fastapi (`docs/en/docs`) |
| FastAPI - `tutorial/first-steps.md` | Markdown | 9 | idem — https://fastapi.tiangolo.com/tutorial/ |
| FastAPI - `tutorial/path-params.md` | Markdown | 6 | idem |
| FastAPI - `tutorial/handling-errors.md` | Markdown | 6 | idem |
| FastAPI - `tutorial/body.md` | Markdown | 4 | idem |
| FastAPI - `tutorial/query-params.md` | Markdown | 3 | idem |
| Python - Built-in Exceptions | HTML | 21 | https://docs.python.org/3/library/exceptions.html |
| Python - The Python Tutorial | HTML | 5 | https://docs.python.org/3/tutorial/index.html |
| Python - Guide Python | PDF | 1 | https://webusers.i3s.unice.fr/~comet/SUPPORTS/Nice-EPU-GB3-BPPP/BPPP-TD0-installPython.pdf  |
| Users API (spécification OpenAPI de test) | YAML | 1 | Créé pour ce projet |

**Licences** : documentation FastAPI sous licence MIT ; documentation Python sous licence de la Python Software Foundation ; `users_api.yaml` est une donnée originale créée pour le projet extraire d’un de mes anciens projets (licence libre) 

**Format PDF** : Guide python en fichier PDF dans `BP-Python.pdf`;  Le chargeur `src/ingestion/pdf_loader.py` (PyMuPDF, extraction page par page) est fourni .

### Reconstituer le corpus si `data/raw/` est absent

```bash
# Documentation FastAPI (clone partiel du dossier docs/en/docs)
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git temp-fastapi
cd temp-fastapi && git sparse-checkout set docs/en/docs && cd ..
# Copier index.md et tutorial/{first-steps,path-params,handling-errors,body,query-params}.md
# vers data/raw/markdown/fastapi/ (et .../tutorial/)
```

Les deux pages HTML Python (`python_exceptions.html`, `python_tutorial.html`) s'enregistrent depuis les URL ci-dessus dans `data/raw/html/`.

---

## 5. Installation

### Prérequis

- Python **3.10 ou supérieur**
- [Ollama](https://ollama.com/download) installé
- ≈ 2 Go d'espace disque (dépendances + modèles) et une connexion Internet au premier lancement

### Étapes

```powershell
# 1. Cloner le dépôt
git clone <URL-du-dépôt>
cd technical-doc-assistant

# 2. Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell
# source .venv/bin/activate       # Linux / macOS

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le modèle de langage local
ollama pull qwen3:1.7b
```

Au premier lancement, le modèle d'embedding `multi-qa-MiniLM-L6-cos-v1` (≈ 90 Mo) est téléchargé automatiquement depuis Hugging Face.

> Aucune clé API ni variable d'environnement n'est requise.

---

## 6. Utilisation

**Toutes les commandes se lancent depuis la racine du projet** (les chemins `data/...` sont relatifs).

### 6.1 Construire les données (si `data/processed/` est absent)

```powershell
python -m src.ingestion.document_processor      # data/processed/documents.json  (9 documents)
python -m src.preprocessing.process_chunks      # data/processed/chunks.json     (72 chunks)
```

### 6.2 Démarrer Ollama

```powershell
ollama serve        # dans un terminal séparé, si le service n'est pas déjà actif
```

### 6.3 Lancer l'interface

```powershell
streamlit run app/app.py
```

Ouvrir http://localhost:8501, saisir une question en anglais (ex. *« How can I declare a path parameter in FastAPI? »*), puis consulter :

- l'onglet **Réponse** : réponse générée et citations `[SOURCE: chunk_id]` ;
- l'onglet **Chunks récupérés** : passages utilisés, identifiants, source et score ;
- l'onglet **Debug** : contexte brut et prompt envoyés au LLM.

La barre latérale permet de choisir le retriever, `top_k`, le modèle Ollama et la température.

### 6.4 Utiliser le pipeline en ligne de commande

```python
from src.rag.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
result = pipeline.ask("How do I handle HTTP 404 errors in FastAPI?")
print(result["answer"])
for s in result["sources"]:
    print(s["chunk_id"], round(s["score"], 3))
```

### 6.5 Questions d'exemple

| Type | Question | Comportement attendu |
|---|---|---|
| Explicite | *How can I define query parameters?* | Réponse avec exemples, chunks `QUERY-PARAMS` |
| Multi-passages | *What is the difference between path parameters and query parameters?* | Synthèse de plusieurs chunks |
| Reformulation | *How can I send additional information to an API using the URL?* | Cas difficile |
| Hors corpus | *How can I deploy a FastAPI application to Kubernetes?* | Refus : information absente |

---

## 7. Paramètres du système

| Paramètre | Valeur | Emplacement |
|---|---|---|
| `chunk_size` / `overlap` | 2 000 / 300 caractères | `src/preprocessing/process_chunks.py` |
| Modèle d'embedding | `multi-qa-MiniLM-L6-cos-v1` (384 dim) | `src/retrieval/semantic_retriever.py` (`MODEL_NAME`) |
| Type d'index | `faiss.IndexFlatIP` sur vecteurs normalisés | `semantic_retriever.py` |
| `top_k` | 5 par défaut dans l'interface (réglable de 1 à 10) ; `RAGPipeline` | `app/app.py` · `rag_pipeline.py` |
| Query Expansion | Désactivée (`use_query_expansion=False`) | `SemanticRetriever` / `query_expander.py` |
| Hybride | RRF pondéré, `k=60`, `alpha=0.7` par défaut, `candidate_k=10` | `src/retrieval/hybrid_retriever.py` |
| LLM | `qwen3:1.7b` via Ollama, `temperature=0.1` | `rag_pipeline.py` · barre latérale |
| URL Ollama | `http://localhost:11434/api/chat` | `rag_pipeline.py` · barre latérale |

---

## 8. Évaluation et résultats

### 8.1 Protocole

- **30 questions** réparties en 5 catégories de 6 : *lexical*, *semantic*, *technical*, *complex*, *out_of_corpus* (`data/evaluation/evaluation_queries.json`).
- **2 160 jugements de pertinence** (30 questions × 72 chunks), échelle 0 à 3 ; un chunk est considéré pertinent à partir de **2** (`data/evaluation/relevance_judgments_completed.csv`).
- Les métriques de classement sont calculées sur les **24 questions répondables** ; les 6 questions hors corpus n'ont aucun chunk pertinent et sont évaluées séparément (comportement d'abstention).
- Métriques : **MRR**, **Precision@k**, **nDCG@k**, **Recall@k**.
- Les modèles d'embedding sont pré-entraînés et non ajustés sur le corpus : il n'y a pas de jeu d'entraînement, donc pas de fuite entre entraînement et évaluation.

### 8.2 Commandes

```powershell
python -m src.evaluation.validate_judgments     # vérifie la cohérence des jugements
python -m src.evaluation.run_evaluation         # BM25, TF-IDF, hybride, sémantique, cross-encoder
python tune_alpha.py                            # balayage du poids alpha de l'hybride
python evaluate_all.py                          # comparaison de configurations
python error_analysis.py                        # results/error_analysis_report.txt
python run_rag_evaluation.py                    # génération RAG sur les 30 questions (Ollama requis)
```

La génération sur 30 questions prend plusieurs minutes par question sur CPU avec `qwen3:1.7b`.

### 8.3 Comparaison des retrievers (`top_k = 3`, 24 questions répondables)

| Retriever | MRR | P@3 | nDCG@3 | Recall@3 |
|---|---|---|---|---|
| BM25 | 0.514 | 0.417 | 0.342 | 0.184 |
| TF-IDF | 0.611 | 0.417 | 0.390 | 0.181 |
| Hybride RRF à poids égaux (all-MiniLM + BM25) | 0.847 | 0.556 | 0.503 | 0.245 |
| Sémantique `all-MiniLM-L6-v2` | 0.875 | 0.653 | 0.617 | 0.275 |
| Sémantique `all-MiniLM-L6-v2` + cross-encoder | 0.806 | 0.625 | 0.592 | 0.258 |
| **Sémantique `multi-qa-MiniLM-L6-cos-v1`** | **0.889** | **0.694** | **0.621** | **0.287** |
| Sémantique multi-qa + Query Expansion | 0.847 | 0.625 | 0.573 | 0.256 |
| Hybride pondéré α = 0.7 (multi-qa) | 0.785 | 0.667 | 0.549 | 0.274 |

*Sources : les cinq premières lignes proviennent de `results/retriever_evaluation_summary.csv`. Les trois dernières sont recalculées sur les mêmes 24 questions à partir des sorties de `evaluate_all.py` (moyenne sur 30 questions avec 0 pour les 6 questions hors corpus, ramenée à 24 par le facteur 30/24). Ce recalcul reproduit exactement les valeurs officielles de BM25 (0.514 / 0.417 / 0.342).*

### 8.4 Balayage du poids alpha (hybride pondéré, multi-qa, 24 questions)

`score = alpha / (k + rang_sémantique) + (1 − alpha) / (k + rang_BM25)` — `alpha = 0` correspond à BM25 seul, `alpha = 1` au sémantique seul.

| alpha | MRR | P@3 | nDCG@3 |
|---|---|---|---|
| 0.0 | 0.514 | 0.417 | 0.342 |
| 0.2 | 0.785 | 0.570 | 0.490 |
| 0.4 | 0.757 | 0.597 | 0.481 |
| 0.5 | 0.792 | 0.653 | 0.541 |
| 0.6 | 0.799 | 0.694 | 0.562 |
| 0.7 | 0.785 | 0.667 | 0.549 |
| 0.8 | 0.785 | 0.667 | 0.549 |
| 0.9 | 0.826 | 0.667 | 0.557 |
| **1.0** | **0.889** | **0.694** | **0.621** |

### 8.5 Effet de `top_k`

Le passage de `top_k = 3` à `top_k = 5` (mesuré avec la Query Expansion activée) fait passer le **Recall de 0.256 à 0.410**. Un `top_k` plus grand fournit plus de matière au LLM pour les questions qui nécessitent plusieurs passages.

### 8.6 Lecture des résultats

- Le **retrieval sémantique pur** obtient les meilleurs MRR et nDCG@3 ; l'hybride n'améliore pas le classement sur ce corpus, y compris avec un poids optimisé.
- BM25 seul est nettement plus faible, et la fusion RRF ramène ses erreurs dans le classement : les deux méthodes se trompent sur les mêmes questions reformulées.
- Le **cross-encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) dégrade les résultats (MRR 0.875 → 0.806) et multiplie la latence par presque 50.
- La **Query Expansion** par dictionnaire de synonymes dégrade le MRR.
-  Avec 24 questions, un seul changement de rang modifie le MRR de plusieurs centièmes : les écarts de l'ordre de 0.01 à 0.05 (par exemple entre les deux modèles d'embedding) sont à lire comme des **tendances**, pas comme des différences établies.

### 8.7 Génération

Les réponses sur les 30 questions sont enregistrées dans `results/rag_generation_results*.json`. Observations :

- Les **6 questions hors corpus** reçoivent toutes une réponse d'abstention, sans source inventée.
- La qualité des réponses dépend du petit LLM local : voir les limites ci-dessous.

### 8.8 Analyse d'erreurs

Rapport complet : `results/error_analysis_report.txt`. Principales catégories :

| Catégorie | Exemple | Cause probable |
|---|---|---|
| Écart de vocabulaire | Q08 *« send additional information using the URL »* | La question et la documentation (*query parameters*) n'emploient pas les mêmes termes |
| Chunks voisins | Q01 *« declare a path parameter »* | `body.md` mentionne aussi les paramètres de chemin et passe devant `path-params.md` |
| Lacune du corpus | Q17 *« try and except in Python »* | Le corpus contient la référence des exceptions, pas la syntaxe `try/except` |

---

## 9. Limites connues

- **Corpus restreint** (72 chunks, 3 sources) : les conclusions sur BM25 et l'hybride ne sont pas généralisables à un grand corpus hétérogène.
- **Petit LLM local** : `qwen3:1.7b` peut mélanger français et anglais, citer des **URL de documentation inventées** dans la section « sources ». Les sources fiables sont les identifiants `chunk_id` et l'onglet *Chunks récupérés*.
- **Abstention portée par le prompt uniquement** : il n'y a pas de seuil de confiance sur le score de similarité en amont du LLM.
- **Pas d'historique de conversation** dans l'interface actuelle : chaque question est traitée indépendamment.
- **Index FAISS reconstruit à chaque démarrage** (quelques secondes pour 72 chunks) ; pas de persistance sur disque.
- **Évaluation de la génération non systématique** : les réponses sont analysées qualitativement ; il n'y a pas de score automatique de fidélité aux sources.

### Pistes d'amélioration

1. Seuil de confiance sur le score FAISS maximal pour refuser avant l'appel au LLM.
2. HyDE (document hypothétique) pour combler l'écart de vocabulaire.
3. Titre de section ajouté au contenu des chunks pour lever l'ambiguïté entre documents voisins.
4. Passer à un LLM plus grand (ex. API Groq ou modèle Ollama plus large).
5. Évaluation humaine de la fidélité et de l'exactitude sur un échantillon de réponses.

---

## 10. Dépannage

| Symptôme | Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Commande lancée hors de la racine | `cd` à la racine du projet, puis relancer |
| `FileNotFoundError: data/processed/chunks.json` | Données non générées | Exécuter les deux commandes du §6.1 |
| « Connexion à Ollama impossible » | Ollama non démarré ou modèle absent | `ollama serve` puis `ollama pull qwen3:1.7b` |
| Réponse très lente (1 à 5 min) | LLM exécuté sur CPU | Normal avec `qwen3:1.7b` ; réduire `top_k` |
| Téléchargement du modèle d'embedding bloqué | Pas d'accès à Hugging Face | Vérifier la connexion Internet au premier lancement |

---

## 11. Reproductibilité, licences et usage de l'IA

**Reproductibilité**

- Dépendances et versions : `requirements.txt` (versions fixées).
- Les embeddings et les classements de retrieval sont déterministes ; la génération du LLM (`temperature = 0.1`) ne l'est pas strictement.
- Configuration de référence : `multi-qa-MiniLM-L6-cos-v1`, FAISS `IndexFlatIP`, chunks 2 000 / 300, `qwen3:1.7b` via Ollama. Expériences réalisées en décembre 2026.

**Données** : voir §4 pour la provenance et les licences. Aucune donnée personnelle n'est utilisée.

**Usage de l'IA générative** : Le modèle **Qwen3 (Ollama)** est un composant du système lui-même. Les résultats rapportés proviennent des exécutions du code de ce dépôt.

---
