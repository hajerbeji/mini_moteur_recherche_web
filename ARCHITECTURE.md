# Architecture du Projet

## Vue d'ensemble

Le système suit une architecture classique de moteur de recherche composée de trois phases principales :
1.  **Collecte** (Crawling)
2.  **Indexation** (Preprocessing & Indexing)
3.  **Recherche** (Retrieval & Ranking)

## Structure des Dossiers

```
mini_moteur_recherche_web/
├── data/               # Données brutes et métadonnées
├── results/            # Index sauvegardés et logs de recherche
├── src/                # Code source des modules
│   ├── crawler.py      # Module de collecte
│   ├── indexer.py      # Structure d'index inversé
│   ├── retrieval.py    # Modèles (Vector, Boolean, BM25)
│   ├── tokenizer.py    # Analyse lexicale
│   ├── preprocessor.py # Nettoyage et stemming
│   ├── evaluator.py    # Métriques d'évaluation
│   └── app.py          # Interface Web (Flask)
├── main.py             # Point d'entrée CLI principal
├── requirements.txt    # Dépendances Python
└── README.md           # Documentation utilisateur
```

## Modules Détaillés

### 1. Module de Collecte (`src/crawler.py`)
- Utilise `requests` et `BeautifulSoup`.
- Récupère des pages "Aléatoires" de Wikipédia FR.
- Extrait le texte principal et stocke sous format `docID: contenu`.

### 2. Prétraitement (`src/preprocessor.py`)
Pipeline de transformation du texte :
- **Tokenization** : Découpage en mots.
- **Minuscules** : Normalisation.
- **Stopwords** : Suppression des mots vides (le, la, de...).
- **Stemming** : Réduction aux racines (PorterStemmer/FrenchStemmer).

### 3. Indexation (`src/indexer.py`)
- Construit un index inversé en mémoire.
- Sauvegarde au format JSON.
- Stocke aussi les fréquences (TF) et longueurs de documents pour les calculs de poids.

### 4. Recherche (`src/retrieval.py`)
Implémente trois stratégies :
- **BooleanModel** : Opérations ensemblistes strictes.
- **VectorModel** : Représentation vectorielle + Cosine Similarity. Utilise TF-IDF.
- **BM25Model** : Modèle probabiliste via la librairie `rank_bm25`.

## Technologies
- **Langage** : Python 3.x
- **Web Framework** : Flask
- **NLP** : NLTK
- **Math** : NumPy (implicite via scikit-learn ou calculs directs)
