import math
from collections import defaultdict

class AdvancedRanking:
    """Combine plusieurs critères pour un ranking plus efficace"""
    
    def __init__(self, inverted_index):
        self.index = inverted_index
        self.pagerank_scores = {}
        self.document_freshness = {}
        self.field_weights = defaultdict(float)
    
    def calculate_pagerank(self, link_graph, iterations=10, damping_factor=0.85):
        """
        Simule PageRank pour les documents liés
        
        Args:
            link_graph: Dict {doc_id: [linked_doc_ids]}
            iterations: Nombre d'itérations
            damping_factor: Facteur d'amortissement (0.85 par défaut)
        """
        docs = set()
        for source in link_graph:
            docs.add(source)
            docs.update(link_graph[source])
        
        # Initialiser les scores à 1
        scores = {doc: 1.0 / len(docs) for doc in docs}
        
        # Itérations
        for _ in range(iterations):
            new_scores = {}
            for doc in docs:
                # Composante d'amortissement
                rank = (1 - damping_factor) / len(docs)
                
                # Ajouter les contributions des documents pointant vers celui-ci
                for source in link_graph:
                    if doc in link_graph[source]:
                        rank += damping_factor * scores[source] / len(link_graph[source])
                
                new_scores[doc] = rank
            
            scores = new_scores
        
        self.pagerank_scores = scores
        return scores
    
    def set_document_freshness(self, doc_freshness_scores):
        """
        Définit les scores de fraîcheur pour les documents
        
        Args:
            doc_freshness_scores: Dict {doc_id: freshness_score (0-1)}
        """
        self.document_freshness = doc_freshness_scores
    
    def combined_score(self, tfidf_score, doc_id, weights=None):
        """
        Combine TF-IDF avec PageRank et fraîcheur
        
        Args:
            tfidf_score: Score TF-IDF
            doc_id: ID du document
            weights: Dict {'tfidf': 0.6, 'pagerank': 0.3, 'freshness': 0.1}
        
        Returns:
            Score combiné
        """
        if weights is None:
            weights = {'tfidf': 0.6, 'pagerank': 0.3, 'freshness': 0.1}
        
        score = 0
        
        # Composante TF-IDF
        score += weights['tfidf'] * tfidf_score
        
        # Composante PageRank
        pagerank = self.pagerank_scores.get(doc_id, 0.01)
        score += weights['pagerank'] * pagerank
        
        # Composante Fraîcheur
        freshness = self.document_freshness.get(doc_id, 0.5)
        score += weights['freshness'] * freshness
        
        return score
    
    def rerank_results(self, results, weights=None):
        """
        Réclasse les résultats selon les critères combinés
        
        Args:
            results: [(doc_id, tfidf_score), ...]
            weights: Dict de poids
        
        Returns:
            Résultats réclassés
        """
        reranked = []
        for doc_id, tfidf_score in results:
            combined = self.combined_score(tfidf_score, doc_id, weights)
            reranked.append((doc_id, combined))
        
        return sorted(reranked, key=lambda x: x, reverse=True)

# Intégration dans main.py
def demo_advanced_ranking(documents):
    from src.retrieval import VectorModel
    from src.indexer import InvertedIndex
    
    # Simuler un graphe de liens (par exemple, références entre documents)
    link_graph = {
        1: [2, 4],      # Doc 1 pointe vers docs 2 et 4
        2: [3, 5],
        3: [],
        4: [],
        5: []
    }
    
    # Scores de fraîcheur (documents plus récents = score élevé)
    freshness = {
        1: 0.9,
        2: 0.85,
        3: 0.7,
        4: 0.95,
        5: 0.75
    }
    
    # Créer le module de ranking
    index = InvertedIndex()
    ranking = AdvancedRanking(index)
    ranking.calculate_pagerank(link_graph)
    ranking.set_document_freshness(freshness)
    
    # Résultats TF-IDF simples
    tfidf_results = [(1, 0.8), (2, 0.75), (3, 0.6)]
    
    # Réclasser
    weights = {'tfidf': 0.6, 'pagerank': 0.3, 'freshness': 0.1}
    reranked = ranking.rerank_results(tfidf_results, weights)
    
    print("\n--- Avant réclassement (TF-IDF) ---")
    for doc_id, score in tfidf_results:
        print(f"  Doc {doc_id}: {score:.4f}")
    
    print("\n--- Après réclassement (Combiné) ---")
    for doc_id, score in reranked:
        print(f"  Doc {doc_id}: {score:.4f}")
