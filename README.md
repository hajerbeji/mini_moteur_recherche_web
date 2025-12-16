# Mini Moteur de Recherche Web

Un moteur de recherche complet développé en Python, capable d'indexer et de rechercher des documents textuels en utilisant des modèles de Recherche d'Information (RI) classiques (Vectoriel TF-IDF, Booléen, BM25).

## Fonctionnalités

### 1. Collecte de Données
- Crawler Wikipédia (`src/crawler.py`) récupérant des articles aléatoires.
- Stockage structuré (ID, contenu, métadonnées).

### 2. Indexation
- **Prétraitement** : Tokenization, Stop-word filtering, Stemming.
- **Index Inversé** : Structure efficace `Terme -> Liste(Documents)`.
- **Modèles** :
    - **Booléen** : Recherche exacte (AND).
    - **Vectoriel** : Pondération TF-IDF et similarité cosinus.
    - **BM25** : Modèle probabiliste avancé.

### 3. Recherche & Interface
- **CLI** : Interface en ligne de commande interactive (`main.py`).
- **Web** : Interface web simple avec Flask (`src/app.py`).
- **Fonctionnalités avancées** : Extension de requête, Fuzzy search.

### 4. Évaluation
- Calcul de Précision, Rappel, F-Mesure.
- Métriques avancées (MAP, NDCG).

## Installation

1. Cloner le projet :
   ```bash
   git clone <URL_DU_REPO>
   cd mini_moteur_recherche_web
   ```

2. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

3. Télécharger les ressources NLTK (si nécessaire) :
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   ```

## Utilisation

### 1. Collecter des données (si nécessaire)
Le projet nécessite des documents dans `data/documents.txt`. Pour en récupérer 50 nouveaux :
```bash
python src/crawler.py
```

### 2. Lancer le moteur (CLI)
Pour utiliser le moteur en ligne de commande :
```bash
python main.py
```
Cela construira l'index et lancera le mode interactif.

### 3. Lancer l'interface Web
```bash
python src/app.py
```
Accédez à `http://127.0.0.1:5000` dans votre navigateur.

## Architecture

Voir [ARCHITECTURE.md](ARCHITECTURE.md) pour les détails techniques.

## Auteur
- Projet académique d'indexation web.
