import math

class Evaluator:
    @staticmethod
    def precision_at_k(retrieved_docs, relevant_docs, k):
        """Précision@k"""
        top_k = retrieved_docs[:k]
        relevant_in_top_k = len(set(top_k) & set(relevant_docs))
        return relevant_in_top_k / k if k > 0 else 0
    
    @staticmethod
    def recall_at_k(retrieved_docs, relevant_docs, k):
        """Rappel@k"""
        top_k = retrieved_docs[:k]
        relevant_in_top_k = len(set(top_k) & set(relevant_docs))
        return relevant_in_top_k / len(relevant_docs) if relevant_docs else 0
    
    @staticmethod
    def f1_score(precision, recall):
        """F1 Score"""
        if precision + recall == 0:
            return 0
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def mean_average_precision(retrieved_results, relevant_docs, k=10):
        """MAP"""
        if not relevant_docs:
            return 0
        
        ap = 0
        num_relevant = 0
        
        for i, (doc_id, _) in enumerate(retrieved_results[:k]):
            if doc_id in relevant_docs:
                num_relevant += 1
                precision_at_i = num_relevant / (i + 1)
                ap += precision_at_i
        
        return ap / min(len(relevant_docs), k) if relevant_docs else 0
    
    @staticmethod
    def ndcg_at_k(retrieved_results, relevant_docs, k=10):
        """NDCG@k"""
        dcg = 0
        for i, (doc_id, _) in enumerate(retrieved_results[:k]):
            if doc_id in relevant_docs:
                dcg += 1 / math.log2(i + 2)
        
        idcg = 0
        for i in range(min(len(relevant_docs), k)):
            idcg += 1 / math.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0

    @staticmethod
    def mean_reciprocal_rank(retrieved_results, relevant_docs):
        """
        MRR : Mean Reciprocal Rank
        Moyenne des inverses du rang du premier document pertinent trouvé.
        """
        if not relevant_docs:
            return 0
            
        for i, (doc_id, _) in enumerate(retrieved_results):
            if doc_id in relevant_docs:
                return 1 / (i + 1)
                
        return 0
