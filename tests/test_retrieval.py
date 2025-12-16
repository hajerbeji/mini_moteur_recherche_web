import unittest
import math
from src.indexer import InvertedIndex
from src.retrieval import BooleanModel, VectorModel, BM25Model

class TestBooleanModel(unittest.TestCase):
    
    def setUp(self):
        self.index = InvertedIndex()
        self.index.add_document(1, ['blockchain', 'sécurité'])
        self.index.add_document(2, ['blockchain', 'crypto'])
        self.index.add_document(3, ['sécurité', 'protection'])
        self.model = BooleanModel(self.index)
    
    def test_search_single_term(self):
        """Test recherche single terme"""
        result = self.model.search('blockchain')
        self.assertEqual(sorted(result), [1, 2])
    
    def test_search_two_terms_and(self):
        """Test recherche AND"""
        result = self.model.search('blockchain sécurité')
        self.assertEqual(result, )
    
    def test_search_no_results(self):
        """Test recherche sans résultats"""
        result = self.model.search('nonexistent term')
        self.assertEqual(result, [])
    
    def test_search_empty_query(self):
        """Test requête vide"""
        result = self.model.search('')
        self.assertEqual(result, [])

class TestVectorModel(unittest.TestCase):
    
    def setUp(self):
        self.index = InvertedIndex()
        self.index.add_document(1, ['blockchain', 'sécurité', 'transaction'])
        self.index.add_document(2, ['blockchain', 'crypto', 'technologie'])
        self.index.add_document(3, ['sécurité', 'protection'])
        
        self.model = VectorModel(self.index)
        self.model.calculate_tfidf()
    
    def test_tfidf_calculation(self):
        """Test calcul TF-IDF"""
        # Vérifier que la matrice est remplie
        self.assertGreater(len(self.model.tfidf_matrix), 0)
        
        # Chaque document doit avoir des scores
        for doc_id in [1, 2, 3]:
            self.assertIn(doc_id, self.model.tfidf_matrix)
            self.assertGreater(len(self.model.tfidf_matrix[doc_id]), 0)
    
    def test_cosine_similarity(self):
        """Test similarité cosinus"""
        vec1 = {'blockchain': 0.5, 'sécurité': 0.3}
        vec2 = {'blockchain': 0.5, 'sécurité': 0.3}
        
        similarity = self.model.cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(similarity, 1.0)  # Identiques → similitude 1.0
    
    def test_cosine_similarity_different(self):
        """Test similarité cosinus avec vecteurs différents"""
        vec1 = {'blockchain': 1.0}
        vec2 = {'crypto': 1.0}
        
        similarity = self.model.cosine_similarity(vec1, vec2)
        self.assertEqual(similarity, 0)  # Pas d'intersection → similitude 0
    
    def test_search_returns_sorted(self):
        """Test que les résultats sont triés"""
        results = self.model.search(['blockchain'], top_k=3)
        
        # Vérifier que c'est trié décroissant
        for i in range(len(results) - 1):
            self.assertGreaterEqual(results[i], results[i+1])
    
    def test_search_respects_top_k(self):
        """Test que top_k est respecté"""
        results = self.model.search(['blockchain'], top_k=2)
        self.assertLessEqual(len(results), 2)

class TestBM25Model(unittest.TestCase):
    
    def setUp(self):
        self.index = InvertedIndex()
        self.index.add_document(1, ['blockchain', 'sécurité'])
        self.index.add_document(2, ['blockchain', 'crypto'])
        
        self.model = BM25Model(self.index)
        self.model.build([['blockchain', 'sécurité'], ['blockchain', 'crypto']])
    
    def test_search_not_built_raises_error(self):
        """Test que chercher sans build lève une erreur"""
        model = BM25Model(self.index)
        
        with self.assertRaises(ValueError):
            model.search(['blockchain'])
    
    def test_search_returns_results(self):
        """Test que search retourne des résultats"""
        results = self.model.search(['blockchain'])
        self.assertGreater(len(results), 0)
    
    def test_search_top_k(self):
        """Test respect de top_k"""
        results = self.model.search(['blockchain'], top_k=1)
        self.assertEqual(len(results), 1)

if __name__ == '__main__':
    unittest.main()
