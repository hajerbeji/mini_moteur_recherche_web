from flask import Flask, request, render_template_string, redirect, url_for
from tokenizer import Tokenizer
from preprocessor import Preprocessor
from indexer import InvertedIndex
from retrieval import VectorModel, BM25Model
from fuzzy_search import FuzzySearch
from clustering import DocumentClustering
import json
import os
import re
import csv

# --- Configuration des chemins ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # src/
PROJECT_ROOT = os.path.dirname(BASE_DIR)              # root/
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

DOCUMENTS_FILE = os.path.join(DATA_DIR, 'documents.txt')
METADATA_FILE = os.path.join(DATA_DIR, 'metadata.json')
HISTORY_FILE = os.path.join(DATA_DIR, 'history.json')

# Fallback si on lance depuis src/ sans que data soit au bon endroit relatif
if not os.path.exists(DOCUMENTS_FILE):
    if os.path.exists('data/documents.txt'):
        DOCUMENTS_FILE = 'data/documents.txt'
        METADATA_FILE = 'data/metadata.json'
        HISTORY_FILE = 'data/history.json'

def load_documents(filename):
    """Charge les documents depuis un fichier txt"""
    documents = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' in line:
                doc_id, content = line.split(':', 1)
                documents[int(doc_id.replace('doc', ''))] = content.strip()
    return documents

def load_metadata():
    """Charge les métadonnées"""
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {}
    return {}

app = Flask(__name__)

# --- Chargement des Données & Modèles ---
documents = load_documents(DOCUMENTS_FILE)
metadata = load_metadata()

tokenizer = Tokenizer()
preprocessor = Preprocessor()
tokenized_docs = {}
for doc_id, content in sorted(documents.items()):
    tokens = tokenizer.process(content)
    stemmed = preprocessor.stem(tokens)
    tokenized_docs[doc_id] = stemmed

index = InvertedIndex()
for doc_id, tokens in tokenized_docs.items():
    index.add_document(doc_id, tokens)

vector_model = VectorModel(index)
vector_model.calculate_tfidf()

docs_for_bm25 = [tokenized_docs[i] for i in sorted(tokenized_docs.keys())]
bm25_model = BM25Model(index)
bm25_model.build(docs_for_bm25)

# Fonctionnalités Avancées
fuzzy = FuzzySearch()
clustering = DocumentClustering(n_clusters=4) 
cached_clusters = clustering.cluster_documents(documents)

# --- History Management ---
# HISTORY_FILE est défini plus haut

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []

def save_history(query):
    if not query: return
    history = load_history()
    # Eviter doublons consécutifs et limiter à 10
    if query in history:
        history.remove(query)
    history.insert(0, query)
    history = history[:10]
    
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False)

# --- Templates HTML ---

BASE_LAYOUT = """
<!doctype html>
<html>
<head>
    <title>MiniSearch+</title>
    <style>
        :root { --primary: #4a90e2; --secondary: #34495e; --bg: #f5f7fa; --card-bg: #ffffff; --text: #2c3e50; --accent: #e74c3c; }
        body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; padding: 0; background-color: var(--bg); color: var(--text); }
        
        .sticky-header { position: sticky; top: 0; z-index: 1000; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); box-shadow: 0 4px 12px rgba(0,0,0,0.1); padding: 15px 0 10px; }
        .header-top { display: flex; justify-content: space-between; align-items: center; max-width: 1200px; margin: 0 auto; padding: 0 20px; color: white; }
        .header-title { font-size: 1.5em; font-weight: 300; margin: 0; text-decoration: none; color: white; }
        .nav-links a { color: rgba(255,255,255,0.8); text-decoration: none; margin-left: 20px; font-size: 0.9em; transition: color 0.3s; }
        .nav-links a:hover { color: white; }
        
        .search-container { max-width: 800px; margin: 15px auto 10px; text-align: center; padding: 0 20px; }
        .search-form { display: flex; box-shadow: 0 5px 15px rgba(0,0,0,0.2); border-radius: 50px; overflow: hidden; background: white; padding: 5px; }
        input[type="text"] { flex-grow: 1; padding: 12px 25px; border: none; font-size: 16px; outline: none; }
        button { padding: 12px 30px; background-color: var(--primary); color: white; border: none; border-radius: 40px; cursor: pointer; font-size: 16px; font-weight: bold; transition: background 0.3s; }
        button:hover { background-color: #357abd; }

        .container { max-width: 1400px; margin: 30px auto; padding: 0 20px; }
        
        /* Badges & Tags */
        .badge { padding: 3px 8px; border-radius: 4px; color: white; font-weight: bold; font-size: 0.7em; margin-right: 5px; }
        .badge-wiki { background-color: #2ecc71; }
        .badge-news { background-color: #3498db; }
        .badge-tech { background-color: #f39c12; }
        .badge-science { background-color: #9b59b6; }
        .badge-gen { background-color: #95a5a6; }
        .badge-web { background-color: #7f8c8d; }
        
        /* --- DYNAMIC CRAWLING (FALLBACK) --- */
        /* The following Python code block was incorrectly placed here by the user.
           It has been moved to the appropriate Flask route for execution.
           This comment serves as a placeholder for the original requested insertion point.
        if not results_tfidf and not results_bm25:
            print(f"🌍 Aucun résultat pour '{query}'. Tentative de récupération dynamique...")
            from crawler import WikiCrawler  # Import local pour éviter cycles si déplacé
            crawler = WikiCrawler()
            
            # 1. Crawl
            url, html = crawler.fetch_topic(query)
            if html:
                title, content = crawler.extract_content(html)
                if content and len(content) > 100:
                    # 2. Add to Corpus
                    # Trouver le prochain ID
                    existing_ids = sorted(documents.keys())
                    next_id = existing_ids[-1] + 1 if existing_ids else 1
                    doc_id_str = f"doc{next_id}"
                    
                    # Sauvegarde Disque
                    clean_content = content.replace('\n', ' ').replace('\r', '')
                    with open(DOCUMENTS_FILE, 'a', encoding='utf-8') as f:
                        f.write(f"\n{doc_id_str}:{clean_content}")
                        
                    # 3. Update In-Memory Structures
                    documents[next_id] = clean_content
                    # Re-tokenisation du nouveau document
                    doc_tokens = tokenizer.process(clean_content)
                    doc_stemmed = preprocessor.stem(doc_tokens)
                    
                    # Mise à jour Index inversé (Incremental)
                    # Note: L'idéal serait une méthode add_document mais on fait manuel ici
                    indexer.build({next_id: doc_stemmed}) # Reconstruction totale (plus sûr pour idf)
                    # OU indexer.doc_count += 1, indexer.index... (complexe pour idf recalcul)
                    # Pour un mini moteur, rebuilder est acceptable rapidemnet
                    
                    # Mise à jour Index et Modèles
                    # On doit recharger l'index global pour que TF-IDF soit correct (N change)
                    # Optimisation: reconstruire juste si nécessaire. Ici c'est rare.
                    
                    tokenized_docs = {} 
                    # On doit tout re-stemmer ? Non, on a pas gardé les stems en mémoire (sauf si on les stocke)
                    # Simplification: On relance le process complet pour ce prototype
                    # C'est lourd mais fiable.
                    
                    # Build full index again (Fast for <100 docs)
                    new_tokenized_docs = {did: preprocessor.stem(tokenizer.process(txt)) for did, txt in documents.items()}
                    indexer.build(new_tokenized_docs)
                    
                    vector_model = VectorModel(indexer)
                    bm25_model = BM25Model(indexer)
                    bm25_model.build(list(new_tokenized_docs.values()))
                    
                    cached_clusters = clustering.cluster_documents(documents)
                    
                    # 4. Retry Search
                    stemmed_query = preprocessor.stem(query_tokens)
                    results_tfidf = vector_model.search(stemmed_query)
                    results_bm25 = bm25_model.search(stemmed_query)
                    
                    # 5. Add Notification
                    flash_message = f"✨ Nouveau document trouvé et indexé : {title} !"
        */
        /* Highlight - Style amélioré pour meilleure visibilité */
        mark { 
            background-color: #ffeb3b; /* Jaune vif */
            color: #000; 
            padding: 2px 4px; 
            border-radius: 3px; 
            font-weight: bold;
            box-shadow: 0 0 0 2px rgba(255, 235, 59, 0.3);
        }
    </style>
    {% block head %}{% endblock %}
</head>
<body>
    <div class="sticky-header">
        <div class="header-top">
            <a href="/" class="header-title">🔍 MiniSearch+</a>
            <div class="nav-links">
                <a href="/">Recherche</a>
                <a href="/clusters">Explorer par Thèmes</a>
                <a href="/stats">Statistiques</a>
            </div>
        </div>
        <div class="search-container">
            <form class="search-form" method="get" action="/">
                <input type="text" name="q" placeholder="Rechercher (ex: 'Intelligence Artificielle')..." value="{{ query or '' }}" autocomplete="off">
                <button type="submit">Rechercher</button>
            </form>
        </div>
    </div>
    
    <div class="container">
        {% block content %}{% endblock %}
    </div>
</body>
</html>
"""

HOME_PAGE = """
{% extends "base" %}

{% block head %}
<style>
    .results-container { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; }
    @media (max-width: 900px) { .results-container { grid-template-columns: 1fr; } }
    
    .column-header { font-size: 1.5em; color: var(--secondary); margin-bottom: 20px; border-bottom: 3px solid var(--primary); padding-bottom: 10px; display: flex; justify-content: space-between; }
    
    .result-card { background: white; padding: 20px; margin-bottom: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); transition: transform 0.2s; border-left: 5px solid transparent; }
    .result-card:hover { transform: translateY(-3px); box-shadow: 0 8px 15px rgba(0,0,0,0.1); }
    .result-card.vector { border-left-color: #3498db; }
    .result-card.bm25 { border-left-color: #9b59b6; }
    
    .result-title { display: block; font-size: 1.2em; color: #2c3e50; text-decoration: none; font-weight: 600; margin-bottom: 5px; }
    .result-title:hover { color: var(--primary); text-decoration: underline; }
    
    .suggestion-box { background: #d1ecf1; color: #0c5460; padding: 15px; border-radius: 8px; margin-bottom: 20px; text-align: center; }
    .suggestion-box a { font-weight: bold; color: #0c5460; text-decoration: underline; }
    
    .snippet { font-size: 0.95em; color: #555; line-height: 1.5; }
</style>
{% endblock %}

{% block content %}
    <style>
    .history-bar { margin-bottom: 20px; display: flex; align-items: center; flex-wrap: wrap; gap: 10px; }
    .history-label { font-size: 0.9em; color: #7f8c8d; font-weight: bold; }
    .history-item { background: #eef2f7; color: #34495e; padding: 5px 12px; border-radius: 20px; text-decoration: none; font-size: 0.85em; transition: background 0.2s; }
    .history-item:hover { background: #dfe6e9; color: var(--primary); }
    </style>

    {% if history %}
    <div class="history-bar" style="border: 2px solid #4a90e2; padding: 10px; background: #fff;">
        <span class="history-label">🕰️ Vos dernières recherches ({{ history|length }}) :</span>
        {% for h in history %}
            <a href="/?q={{ h }}" class="history-item">{{ h }}</a>
        {% endfor %}
    </div>
    {% else %}
    <div style="padding: 10px; background: #eee; text-align: center; margin-bottom: 20px;">
        <em>(Historique vide ou non chargé)</em>
    </div>
    {% endif %}

    {% if flash_message %}
    <div style="background: #d4edda; color: #155724; padding: 15px; border-radius: 8px; margin-bottom: 20px; border: 1px solid #c3e6cb;">
        {{ flash_message }}
    </div>
    {% endif %}

    {% if suggestion %}
        <div class="suggestion-box">
            💡 Aucune correspondance exacte. Vouliez-vous dire : <a href="/?q={{ suggestion }}">{{ suggestion }}</a> ?
        </div>
    {% endif %}

    {% if query and comparison %}
    <div class="comparison-box">
        <div class="comp-stat" title="Indice de Jaccard : (Documents Communs / Total Docs Uniques) * 100">
            <span class="comp-val">{{ comparison.similarity }}%</span>
            <span class="comp-label">Similarité (Jaccard)</span>
        </div>
        <div class="comp-stat">
            <span class="comp-val">{{ comparison.common_count }}</span>
            <span class="comp-label">En Commun</span>
        </div>
        <div class="comp-stat">
            <span class="comp-val" style="color: #3498db">{{ comparison.unique_vec }}</span>
            <span class="comp-label">Uniques TF-IDF</span>
        </div>
        <div class="comp-stat">
            <span class="comp-val" style="color: #9b59b6">{{ comparison.unique_bm25 }}</span>
            <span class="comp-label">Uniques BM25</span>
        </div>
    </div>
    {% endif %}

    {% if query %}
        <div class="results-container">
            <!-- Vector Column -->
            <div class="column">
                <div class="column-header">
                    <span>⚡ Vectoriel (TF-IDF)</span>
                    <span class="badge" style="background:#34495e">{{ vector_results|length }}</span>
                </div>
                {% for doc_id, score in vector_results %}
                    {% set content = documents[doc_id] %}
                    {% set meta = metadata.get('doc' ~ doc_id, {}) %}
                    <div class="result-card vector">
                        <a class="result-title" href="{{ '/view/' ~ doc_id }}?q={{ query }}">
                            {{ meta.get('title', 'Document ' ~ doc_id) }}
                        </a>
                        <div class="result-meta">
                            <span class="score-tag">Score: {{ score|round(2) }}</span>
                            {% if comparison and doc_id in comparison.common_ids %}
                                <span class="match-tag" title="Trouvé par les deux modèles">★ Commun</span>
                            {% endif %}
                            <span class="badge {{ get_source_badge_class(get_source(content, doc_id)) }}">{{ get_source(content, doc_id) }}</span>
                            {% if meta.url %}
                                <div class="source-url" title="{{ meta.url }}">
                                    {{ meta.url }}
                                </div>
                            {% endif %}
                        </div>
                        <div class="snippet">
                            {{ highlight(content[:200], query_tokens) }}...
                        </div>
                    </div>
                {% else %}
                    <p>Aucun résultat.</p>
                {% endfor %}
            </div>

            <!-- BM25 Column -->
            <div class="column">
                <div class="column-header">
                    <span>📊 Probabiliste (BM25)</span>
                    <span class="badge" style="background:#34495e">{{ bm25_results|length }}</span>
                </div>
                {% for idx, score in bm25_results %}
                    {% set real_id = idx + 1 %}
                    {% set content = documents[real_id] %}
                    {% set meta = metadata.get('doc' ~ real_id, {}) %}
                    <div class="result-card bm25">
                        <a class="result-title" href="{{ '/view/' ~ real_id }}?q={{ query }}">
                            {{ meta.get('title', 'Document ' ~ real_id) }}
                            {% if comparison and real_id in comparison.common_ids %}
                                <span class="match-tag" title="Trouvé par les deux modèles">★ Commun</span>
                            {% endif %}
                        </a>
                        <div style="margin-bottom:8px; font-size:0.85em;">
                            <span class="badge {{ get_source_badge_class(get_source(content, real_id)) }}">{{ get_source(content, real_id) }}</span>
                            <span style="color:#7f8c8d">Score: {{ "%.4f"|format(score) }}</span>
                        </div>
                        <div class="snippet">
                            {{ highlight(content[:200], query_tokens) }}...
                        </div>
                    </div>
                {% else %}
                    <p>Aucun résultat.</p>
                {% endfor %}
            </div>
        </div>
    {% endif %}
{% endblock %}
"""

CLUSTERS_PAGE = """
{% extends "base" %}
{% block head %}
<style>
    .clusters-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }
    .cluster-card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
    .cluster-title { font-size: 1.2em; color: var(--primary); margin-bottom: 15px; border-bottom: 2px solid #eee; padding-bottom: 10px; }
    .doc-list { list-style: none; padding: 0; margin: 0; }
    .doc-list li { margin-bottom: 8px; font-size: 0.9em; }
    .doc-list a { text-decoration: none; color: #555; }
    .doc-list a:hover { color: var(--primary); }
</style>
{% endblock %}

{% block content %}
    <h1>🌍 Exploration par Thèmes (Clustering)</h1>
    <p style="margin-bottom: 30px; color: #666;">Les documents ont été regroupés automatiquement par similarité de contenu.</p>
    
    <div class="clusters-grid">
        {% for cluster_id, doc_ids in clusters.items() %}
        <div class="cluster-card">
            <div class="cluster-title">📁 Thème {{ cluster_id + 1 }}</div>
            <ul class="doc-list">
                {% for doc_id in doc_ids %}
                    <li>
                        <a href="/view/{{ doc_id }}">
                            📄 {{ metadata.get('doc' ~ doc_id, {}).get('title', 'Document ' ~ doc_id) }}
                        </a>
                    </li>
                {% endfor %}
            </ul>
        </div>
        {% endfor %}
    </div>
{% endblock %}
"""

STATS_PAGE = """
{% extends "base" %}
{% block content %}
    <h1>📈 Statistiques du Moteur</h1>
    <div style="background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05);">
        <p><strong>Nombre de documents :</strong> {{ doc_count }}</p>
        <p><strong>Nombre de termes indexés :</strong> {{ term_count }}</p>
        
        <h3>Dernière évaluation</h3>
        {% if metrics %}
            <div style="background: white; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); margin-bottom: 30px;">
                <h3 style="color: var(--primary); margin-top: 0; font-size: 1.1em;">Comparaison des Modèles (Moyenne sur {{ metrics.count }} requêtes)</h3>
                <table style="width: 100%; border-collapse: collapse; margin-top: 15px;">
                    <thead>
                        <tr style="background: #f8f9fa;">
                            <th style="padding: 12px; text-align: left; border-bottom: 2px solid #eee;">Métrique</th>
                            <th style="padding: 12px; text-align: center; border-bottom: 2px solid #eee;">TF-IDF (Vectoriel)</th>
                            <th style="padding: 12px; text-align: center; border-bottom: 2px solid #eee;">BM25 (Probabiliste)</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td style="padding: 12px; border-bottom: 1px solid #eee;"><strong>MAP</strong> (Mean Average Precision)</td>
                            <td style="padding: 12px; text-align: center; border-bottom: 1px solid #eee; font-weight: bold; color: #2c3e50;">{{ metrics.tfidf.map }}</td>
                            <td style="padding: 12px; text-align: center; border-bottom: 1px solid #eee; font-weight: bold; color: var(--primary);">{{ metrics.bm25.map }}</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border-bottom: 1px solid #eee;"><strong>P@5</strong> (Précision @ 5)</td>
                            <td style="padding: 12px; text-align: center; border-bottom: 1px solid #eee;">{{ metrics.tfidf.p5 }}</td>
                            <td style="padding: 12px; text-align: center; border-bottom: 1px solid #eee;">{{ metrics.bm25.p5 }}</td>
                        </tr>
                        <tr>
                            <td style="padding: 12px; border-bottom: 1px solid #eee;"><strong>MRR</strong> (Mean Reciprocal Rank)</td>
                            <td style="padding: 12px; text-align: center; border-bottom: 1px solid #eee;">{{ metrics.tfidf.mrr }}</td>
                            <td style="padding: 12px; text-align: center; border-bottom: 1px solid #eee;">{{ metrics.bm25.mrr }}</td>
                        </tr>
                    </tbody>
                </table>
            </div>
            
            <h3>Courbes d'Évaluation</h3>
            <div style="display: flex; gap: 20px; flex-wrap: wrap; justify-content: center;">
                <div style="flex: 1; min-width: 450px; text-align: center;">
                    <img src="/static/pr_curve.png" alt="Courbe Précision-Rappel" style="width: 100%; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <p style="font-size: 0.9em; color: #666; margin-top: 10px;">Précision-Rappel (Interpolée)</p>
                </div>
                <div style="flex: 1; min-width: 450px; text-align: center;">
                    <img src="/static/precision_at_k.png" alt="Précision à K" style="width: 100%; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                    <p style="font-size: 0.9em; color: #666; margin-top: 10px;">Précision à K (P@1, P@3, P@5, P@10)</p>
                </div>
            </div>
        {% endif %}
    </div>
{% endblock %}
"""

DOC_VIEW_TEMPLATE = """
<!doctype html>
<html>
<head>
    <title>Document {{ doc_id }}</title>
    <style>
        body { font-family: 'Segoe UI', sans-serif; max-width: 900px; margin: 0 auto; padding: 40px; background: #f9f9f9; color: #333; }
        .container { background: white; padding: 40px; border-radius: 15px; box-shadow: 0 10px 30px rgba(0,0,0,0.1); }
        .back-link { display: inline-block; margin-bottom: 20px; color: #4a90e2; text-decoration: none; font-weight: bold; }
        h1 { margin-top: 0; color: #2c3e50; border-bottom: 2px solid #eee; padding-bottom: 15px; }
        .meta-box { background: #f8f9fa; padding: 20px; border-radius: 8px; margin-bottom: 30px; border-left: 5px solid #4a90e2; }
        .content { line-height: 1.8; font-size: 1.1em; text-align: justify; }
    </style>
</head>
<body>
    <a href="/?q={{ query }}" class="back-link">← Retour aux résultats</a>
    <div class="container">
        <h1>{{ meta.get('title', 'Document ' ~ doc_id) }}</h1>
        <div class="meta-box">
            <p><strong>ID:</strong> doc{{ doc_id }}</p>
            <p><strong>Source:</strong> <span class="badge {{ get_source_badge_class(get_source(content, doc_id)) }}">{{ get_source(content, doc_id) }}</span></p>
            {% if meta.get('url') %}
                <p><strong>URL:</strong> <a href="{{ meta['url'] }}" target="_blank">{{ meta['url'] }}</a></p>
            {% endif %}
        </div>
        <div class="content">{{ content }}</div>
    </div>
</body>
</html>
"""

# --- Helpers ---

def get_source(content, doc_id=None):
    """Détermine la source du document"""
    # Priorité 1: Lire depuis les métadonnées si disponible
    if doc_id and metadata:
        meta = metadata.get(f"doc{doc_id}", {})
        source_type = meta.get('source_type')
        if source_type:
            return source_type
    
    # Priorité 2: Vérifier si c'est un document généré
    if "(Document généré automatiquement" in content:
        return "Généré"
    
    # Fallback: Web générique
    return "Web"

def get_source_badge_class(source):
    """Retourne la classe CSS pour le badge de source"""
    source_lower = source.lower()
    
    if 'wikipedia' in source_lower:
        return 'badge-wiki'
    elif any(x in source_lower for x in ['monde', 'bbc', 'news']):
        return 'badge-news'
    elif any(x in source_lower for x in ['tech', 'ars', 'wired']):
        return 'badge-tech'
    elif any(x in source_lower for x in ['science', 'phys']):
        return 'badge-science'
    elif 'généré' in source_lower or 'generated' in source_lower:
        return 'badge-gen'
    else:
        return 'badge-web'

def highlight(text, tokens, original_query=""):
    """Surligne les tokens dans le texte avec une meilleure visibilité"""
    if not tokens and not original_query: 
        return text
    
    # Utiliser la requête originale si disponible pour un meilleur highlighting
    terms_to_highlight = []
    
    if original_query:
        # Extraire les mots de la requête originale
        terms_to_highlight = [word.strip() for word in original_query.split() if len(word.strip()) > 2]
    
    # Ajouter aussi les tokens stemmés pour capturer les variations
    if tokens:
        terms_to_highlight.extend(tokens)
    
    # Supprimer les doublons
    terms_to_highlight = list(set(terms_to_highlight))
    
    # Surligner chaque terme
    for term in terms_to_highlight:
        if len(term) < 2:  # Ignorer les termes trop courts
            continue
        # Regex pour matcher le terme et ses variations (case insensitive)
        # \b pour word boundary, \w* pour capturer les variations (ex: "intelligence" -> "intelligente")
        pattern = rf"\b({re.escape(term)}\w*)\b"
        text = re.sub(pattern, r"<mark>\1</mark>", text, flags=re.IGNORECASE)
    
    return text

# --- Routes ---

@app.route("/", methods=["GET"])
def home():
    query = request.args.get("q", "").strip()
    vector_results = []
    bm25_results = []
    suggestion = None
    query_tokens = []
    
    if query:
        save_history(query) # Sauvegarder l'historique
        
        qt = tokenizer.process(query)
        qs = preprocessor.stem(qt)
        query_tokens = qs # Pour le highlighting
        
        # Recherche Vectorielle
        v_res = vector_model.search(qs, top_k=20)
        vector_results = [(d, s) for d, s in v_res if s > 0]
        
        # Recherche BM25
        bm25_results = bm25_model.search(qs, top_k=20)
        
        # Fuzzy Search si peu de résultats
        if len(vector_results) < 2 and len(bm25_results) < 2:
            corrected = fuzzy.correct_query(query, list(index.index.keys()), interactive=False)
            if corrected != query:
                suggestion = corrected
        
        # --- DYNAMIC CRAWLING (FALLBACK) ---
        if not vector_results and not bm25_results:
            print(f"🌍 Aucun résultat pour '{query}'. Tentative de récupération dynamique...")
            try:
                from crawler import WikiCrawler  # Import local
                crawler = WikiCrawler()
                
                # 1. Crawl
                url, html = crawler.fetch_topic(query)
                if html:
                    title, content = crawler.extract_content(html)
                    if content and len(content) > 100:
                        # 2. Add to Corpus
                        existing_ids = sorted(documents.keys())
                        next_id = existing_ids[-1] + 1 if existing_ids else 1
                        
                        # Sauvegarde Disque (Docs + Metadata)
                        clean_content = content.replace('\n', ' ').replace('\r', '')
                        with open(DOCUMENTS_FILE, 'a', encoding='utf-8') as f:
                            f.write(f"\ndoc{next_id}:{clean_content}")
                            
                        # Metadata
                        new_meta = {
                            'title': title,
                            'url': url,
                            'date': "Now",
                            'length': len(content)
                        }
                        metadata[f"doc{next_id}"] = new_meta
                        # On ne sauvegarde pas metadata.json ici pour perf/simplicité, 
                        # ou on pourrait l'ajouter si critique.
                        
                        # 3. Update In-Memory Structures
                        documents[next_id] = clean_content
                        
                        # Build full index again (Fast check)
                        new_tokenized_docs = {did: preprocessor.stem(tokenizer.process(txt)) for did, txt in documents.items()}
                        indexer.build(new_tokenized_docs)
                        
                        vector_model.__init__(indexer) # Reset
                        bm25_model.build(list(new_tokenized_docs.values()))
                        
                        # 4. Retry Search
                        v_res = vector_model.search(qs, top_k=20)
                        vector_results = [(d, s) for d, s in v_res if s > 0]
                        bm25_results = bm25_model.search(qs, top_k=20)
                        
                        # 5. Add Notification
                        flash_message = f"✨ Nouveau document trouvé et indexé : {title} !"
            except Exception as e:
                print(f"Erreur dynamic crawl: {e}")

    # --- Comparaison des Modèles ---
    comparison = None
    if vector_results and bm25_results:
        vec_ids = set(doc_id for doc_id, _ in vector_results)
        bm25_ids = set(idx + 1 for idx, _ in bm25_results)
        
        common = vec_ids.intersection(bm25_ids)
        unique_vec = vec_ids - bm25_ids
        unique_bm25 = bm25_ids - vec_ids
        
        similarity = len(common) / len(vec_ids.union(bm25_ids)) * 100 if vec_ids or bm25_ids else 0
        
        comparison = {
            'common_count': len(common),
            'unique_vec': len(unique_vec),
            'unique_bm25': len(unique_bm25),
            'similarity': round(similarity, 1),
            'common_ids': common
        }

    history = load_history()

    # Template Rendering avec héritage "à la main" via render_template_string
    # On injecte les blocs dans BASE_LAYOUT
    final_html = BASE_LAYOUT.replace("{% block content %}{% endblock %}", HOME_PAGE)
    
    # ... (rest of template injection) ... 
    
    full_home = BASE_LAYOUT.replace("{% block head %}{% endblock %}", 
                                    """<style>
    .results-container { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; }
    @media (max-width: 900px) { .results-container { grid-template-columns: 1fr; } }
    .column-header { font-size: 1.5em; color: var(--secondary); margin-bottom: 20px; border-bottom: 3px solid var(--primary); padding-bottom: 10px; display: flex; justify-content: space-between; }
    .result-card { background: white; padding: 20px; margin-bottom: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); transition: transform 0.2s; border-left: 5px solid transparent; }
    .result-card:hover { transform: translateY(-3px); box-shadow: 0 8px 15px rgba(0,0,0,0.1); }
    .result-card.vector { border-left-color: #3498db; }
    .result-card.bm25 { border-left-color: #9b59b6; }
    .result-title { display: block; font-size: 1.2em; color: #2c3e50; text-decoration: none; font-weight: 600; margin-bottom: 5px; }
    .result-title:hover { color: var(--primary); text-decoration: underline; }
    .suggestion-box { background: #d1ecf1; color: #0c5460; padding: 15px; border-radius: 8px; margin-bottom: 20px; text-align: center; }
    .suggestion-box a { font-weight: bold; color: #0c5460; text-decoration: underline; }
    .snippet { font-size: 0.95em; color: #555; line-height: 1.5; }
    /* Ensure columns stretch equally */
    .results-container { align-items: stretch; }
    .column { display: flex; flex-direction: column; }
    /* Comparison Dashboard */
    .comparison-box { background: linear-gradient(to right, #f8f9fa, #eef2f3); padding: 15px 25px; border-radius: 12px; margin-bottom: 30px; border: 1px solid #e1e4e8; display: flex; justify-content: space-around; align-items: center; box-shadow: 0 2px 5px rgba(0,0,0,0.05); }
    .comp-stat { text-align: center; }
    .comp-val { font-size: 1.8em; font-weight: bold; color: #2c3e50; display: block; }
    .comp-label { font-size: 0.85em; text-transform: uppercase; letter-spacing: 1px; color: #7f8c8d; }
    .match-tag { font-size:0.75em; background: #2ecc71; color: white; padding: 2px 6px; border-radius: 10px; margin-left:10px; vertical-align: middle; }
    .source-url { font-size: 0.8em; color: #006621; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    </style>"""
    ).replace("{% block content %}{% endblock %}", 
              HOME_PAGE.replace('{% extends "base" %}', '').replace('{% block head %}', '').replace('{% endblock %}', '').replace('{% block content %}', '')
             )

    return render_template_string(
        full_home,
        query=query,
        vector_results=vector_results,
        bm25_results=bm25_results,
        suggestion=suggestion,
        documents=documents,
        metadata=metadata,
        get_source=get_source,
        get_source_badge_class=get_source_badge_class,
        highlight=highlight,
        query_tokens=query_tokens,
        flash_message=locals().get('flash_message'),
        history=history,
        comparison=comparison
    )

@app.route("/compare", methods=["GET"])
def compare():
    """Render side‑by‑side comparison with similarity explanation."""
    query = request.args.get("q", "").strip()
    vector_results = []
    bm25_results = []
    suggestion = None
    query_tokens = []
    if query:
        save_history(query)
        qt = tokenizer.process(query)
        qs = preprocessor.stem(qt)
        query_tokens = qs
        vector_results = [(d, s) for d, s in vector_model.search(qs, top_k=20) if s > 0]
        bm25_results = bm25_model.search(qs, top_k=20)
        if len(vector_results) < 2 and len(bm25_results) < 2:
            corrected = fuzzy.correct_query(query, list(index.index.keys()), interactive=False)
            if corrected != query:
                suggestion = corrected
    # Compute Jaccard similarity
    vec_ids = {doc_id for doc_id, _ in vector_results}
    bm25_ids = {idx + 1 for idx, _ in bm25_results}
    common = vec_ids.intersection(bm25_ids)
    similarity = (len(common) / len(vec_ids.union(bm25_ids)) * 100) if (vec_ids or bm25_ids) else 0
    explanation = ("**Similarity**: TF‑IDF uses cosine similarity between the query vector "
                   "and document vectors; BM25 uses a probabilistic scoring formula based on "
                   "term frequency, document length and inverse document frequency.")
    # Insert explanation before results container
    compare_page = f"<p style='margin-bottom:15px; color:#555;'>{explanation}</p>"
    full_compare = BASE_LAYOUT.replace("{% block content %}{% endblock %}", HOME_PAGE)
    full_compare = full_compare.replace("<div class=\"results-container\">", compare_page + "<div class=\"results-container\">")
    return render_template_string(
        full_compare,
        query=query,
        vector_results=vector_results,
        bm25_results=bm25_results,
        suggestion=suggestion,
        documents=documents,
        metadata=metadata,
        get_source=get_source,
        get_source_badge_class=get_source_badge_class,
        highlight=highlight,
        query_tokens=query_tokens,
        flash_message=locals().get('flash_message'),
        history=load_history(),
        comparison={
            'common_count': len(common),
            'unique_vec': len(vec_ids - bm25_ids),
            'unique_bm25': len(bm25_ids - vec_ids),
            'similarity': round(similarity, 1),
            'common_ids': common
        }
    )
@app.route("/clusters")
def clusters_view():
    # Construction de la page Clusters manuellement
    content_body = CLUSTERS_PAGE.replace('{% extends "base" %}', '').replace('{% block head %}', '').replace('{% endblock %}', '').replace('{% block content %}', '')
    style_block = """<style>
    .clusters-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }
    .cluster-card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
    .cluster-title { font-size: 1.2em; color: var(--primary); margin-bottom: 15px; border-bottom: 2px solid #eee; padding-bottom: 10px; }
    .doc-list { list-style: none; padding: 0; margin: 0; }
    .doc-list li { margin-bottom: 8px; font-size: 0.9em; }
    .doc-list a { text-decoration: none; color: #555; }
    .doc-list a:hover { color: var(--primary); }
    </style>"""
    
    full_page = BASE_LAYOUT.replace("{% block head %}{% endblock %}", style_block).replace("{% block content %}{% endblock %}", content_body)
    
    return render_template_string(
        full_page,
        clusters=cached_clusters,
        documents=documents,
        metadata=metadata
    )

def load_metrics():
    """Charge les métriques depuis le CSV"""
    csv_file = os.path.join(PROJECT_ROOT, 'results', 'evaluation_report.csv')
    if not os.path.exists(csv_file):
        return None
        
    try:
        count = 0
        total_map_tfidf = 0
        total_p5_tfidf = 0
        total_mrr_tfidf = 0
        total_map_bm25 = 0
        total_p5_bm25 = 0
        total_mrr_bm25 = 0
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                count += 1
                total_map_tfidf += float(row.get('MAP_TFIDF', 0))
                total_p5_tfidf += float(row.get('P@5_TFIDF', 0))
                total_mrr_tfidf += float(row.get('MRR_TFIDF', 0))
                
                total_map_bm25 += float(row.get('MAP_BM25', 0))
                total_p5_bm25 += float(row.get('P@5_BM25', 0))
                total_mrr_bm25 += float(row.get('MRR_BM25', 0))
                
        if count == 0: return None
        
        return {
            'count': count,
            'tfidf': {
                'map': round(total_map_tfidf / count, 4),
                'p5': round(total_p5_tfidf / count, 4),
                'mrr': round(total_mrr_tfidf / count, 4)
            },
            'bm25': {
                'map': round(total_map_bm25 / count, 4),
                'p5': round(total_p5_bm25 / count, 4),
                'mrr': round(total_mrr_bm25 / count, 4)
            }
        }
    except Exception as e:
        print(f"Erreur loading metrics: {e}")
        return None

@app.route("/stats")
def stats_view():
    content_body = STATS_PAGE.replace('{% extends "base" %}', '').replace('{% block content %}', '').replace('{% endblock %}', '')
    full_page = BASE_LAYOUT.replace("{% block head %}{% endblock %}", "").replace("{% block content %}{% endblock %}", content_body)
    
    metrics = load_metrics()
    
    return render_template_string(
        full_page,
        doc_count=len(documents),
        term_count=len(index.index),
        metrics=metrics
    )

@app.route("/view/<int:doc_id>")
def view_document(doc_id):
    if doc_id not in documents:
        return "Document introuvable", 404
        
    content = documents[doc_id]
    meta = metadata.get(f"doc{doc_id}", {})
    
    query = request.args.get("q", "")
    return render_template_string(
        DOC_VIEW_TEMPLATE,
        doc_id=doc_id,
        content=content,
        meta=meta,
        get_source=get_source,
        get_source_badge_class=get_source_badge_class,
        query=query
    )

if __name__ == "__main__":
    app.run(debug=True)




