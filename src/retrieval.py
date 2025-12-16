import math
from rank_bm25 import BM25Okapi

class BooleanModel:
    def __init__(self, inverted_index):
        self.index = inverted_index

    def search(self, query):
        """
        Recherche booléenne simple : AND entre les termes.
        Ex : "blockchain securite" -> docs contenant blockchain ET securite
        """
        terms = query.lower().split()
        if not terms:
            return []

        # Premier terme
        result = set(self.index.index.get(terms[0], []))

        # AND avec les suivants
        for term in terms[1:]:
            result = result.intersection(set(self.index.index.get(term, [])))

        return sorted(result)


class VectorModel:
    def __init__(self, inverted_index):
        self.index = inverted_index
        self.tfidf_matrix = {}
    
    def calculate_tfidf(self):
        """Calcule la matrice TF-IDF"""
        N = self.index.doc_count
        
        for term in self.index.index:
            df = self.index.get_df(term)
            idf = math.log10(N / df) if df > 0 else 0
            
            for doc_id in self.index.index[term]:
                tf = self.index.get_tf(doc_id, term)
                tf_weight = math.log(1 + tf)
                
                if doc_id not in self.tfidf_matrix:
                    self.tfidf_matrix[doc_id] = {}
                
                self.tfidf_matrix[doc_id][term] = tf_weight * idf
    
    def cosine_similarity(self, query_vector, doc_vector):
        """Similarité cosinus"""
        dot_product = 0
        query_norm = 0
        doc_norm = 0
        
        for term, score in query_vector.items():
            if term in doc_vector:
                dot_product += score * doc_vector[term]
            query_norm += score ** 2
        
        for score in doc_vector.values():
            doc_norm += score ** 2
        
        if query_norm == 0 or doc_norm == 0:
            return 0
        
        return dot_product / (math.sqrt(query_norm) * math.sqrt(doc_norm))
    
    def search(self, query_tokens, top_k=10):
        """Recherche vectorielle"""
        if not self.tfidf_matrix:
            self.calculate_tfidf()
        
        query_vector = self._get_query_vector(query_tokens)
        scores = {}
        
        for doc_id, doc_vector in self.tfidf_matrix.items():
            scores[doc_id] = self.cosine_similarity(query_vector, doc_vector)
        
        # Filter out 0 scores
        scores = {k: v for k, v in scores.items() if v > 0}
        
        # Sort by score descending
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]
    
    def _get_query_vector(self, query_tokens):
        """Crée le vecteur TF-IDF pour la requête"""
        vector = {}
        N = self.index.doc_count
        
        for term in query_tokens:
            if term in self.index.index:
                df = self.index.get_df(term)
                idf = math.log10(N / df) if df > 0 else 0
                vector[term] = idf
        
        return vector

class BM25Model:
    def __init__(self, inverted_index):
        self.index = inverted_index
        self.bm25 = None
    
    def build(self, tokenized_docs):
        """Construit le modèle BM25"""
        self.bm25 = BM25Okapi(tokenized_docs, k1=1.2, b=0.75)
    
    def search(self, query_tokens, top_k=10):
        """Recherche BM25"""
        if self.bm25 is None:
            raise ValueError("BM25 non construit")
        
        scores = self.bm25.get_scores(query_tokens)
        doc_scores = [(i, scores[i]) for i in range(len(scores)) if scores[i] > 0]
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]
