import unittest
from src.evaluator import Evaluator

class TestEvaluator(unittest.TestCase):
    
    def setUp(self):
        self.evaluator = Evaluator()
    
    def test_precision_at_k(self):
        """Test Precision@k"""
        # Documents retournés : [1, 2, 3]
        # Documents pertinents : [1, 2]
        # Precision@3 = 2/3 ≈ 0.667
        
        precision = self.evaluator.precision_at_k([1, 2, 3], [1, 2], 3)
        self.assertAlmostEqual(precision, 2/3)
    
    def test_precision_perfect(self):
        """Test Precision parfaite"""
        # Tous les résultats sont pertinents
        precision = self.evaluator.precision_at_k([1, 2], [1, 2], 2)
        self.assertEqual(precision, 1.0)
    
    def test_precision_no_relevant(self):
        """Test Precision nulle"""
        precision = self.evaluator.precision_at_k([3, 4], [1, 2], 2)
        self.assertEqual(precision, 0.0)
    
    def test_recall_at_k(self):
        """Test Recall@k"""
        # Documents retournés : [1, 2]
        # Documents pertinents : [1, 2, 3]
        # Recall@2 = 2/3 ≈ 0.667
        
        recall = self.evaluator.recall_at_k([1, 2], [1, 2, 3], 2)
        self.assertAlmostEqual(recall, 2/3)
    
    def test_recall_perfect(self):
        """Test Recall parfait"""
        recall = self.evaluator.recall_at_k([1, 2, 3], [1, 2, 3], 3)
        self.assertEqual(recall, 1.0)
    
    def test_f1_score(self):
        """Test F1 Score"""
        # P=0.8, R=0.6
        # F1 = 2 * (0.8 * 0.6) / (0.8 + 0.6) = 0.686
        
        f1 = self.evaluator.f1_score(0.8, 0.6)
        expected = 2 * (0.8 * 0.6) / (0.8 + 0.6)
        self.assertAlmostEqual(f1, expected)
    
    def test_f1_perfect(self):
        """Test F1 parfait"""
        f1 = self.evaluator.f1_score(1.0, 1.0)
        self.assertEqual(f1, 1.0)
    
    def test_f1_zero(self):
        """Test F1 zéro"""
        f1 = self.evaluator.f1_score(0.0, 0.0)
        self.assertEqual(f1, 0.0)
    
    def test_mean_average_precision(self):
        """Test MAP"""
        results = [(1, 0.9), (2, 0.8), (3, 0.5)]
        relevant = [1, 2]
        
        # P@1 = 1/1 = 1.0
        # P@2 = 2/2 = 1.0
        # MAP = (1.0 + 1.0) / 2 = 1.0
        
        map_score = self.evaluator.mean_average_precision(results, relevant, k=3)
        self.assertEqual(map_score, 1.0)

if __name__ == '__main__':
    unittest.main()
