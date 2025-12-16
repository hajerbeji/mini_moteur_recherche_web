import unittest
from src.indexer import InvertedIndex

class TestInvertedIndex(unittest.TestCase):
    
    def setUp(self):
        self.index = InvertedIndex()
        
        # Ajouter des documents de test
        self.index.add_document(1, ['blockchain', 'sécurité', 'transaction'])
        self.index.add_document(2, ['blockchain', 'crypto', 'technologie'])
        self.index.add_document(3, ['sécurité', 'protection', 'données'])
        self.index.add_document(4, ['technologie', 'innovation', 'futur'])
    
    def test_add_document(self):
        """Test ajout de document"""
        self.assertEqual(self.index.doc_count, 4)
        self.assertIn(1, self.index.index['blockchain'])
        self.assertIn(2, self.index.index['blockchain'])
    
    def test_index_structure(self):
        """Test structure de l'index inversé"""
        # blockchain apparaît dans docs 1 et 2
        self.assertEqual(set(self.index.index['blockchain']), {1, 2})
        
        # sécurité apparaît dans docs 1 et 3
        self.assertEqual(set(self.index.index['sécurité']), {1, 3})
    
    def test_intersection_two_lists(self):
        """Test intersection de deux listes"""
        result = self.index._intersect_two([1, 2, 3], [2, 3, 4])
        self.assertEqual(result, [2, 3])
    
    def test_intersection_two_terms(self):
        """Test intersection avec deux termes"""
        # blockchain ET sécurité → doc 1
        result = self.index.intersection(['blockchain', 'sécurité'])
        self.assertEqual(result, )
    
    def test_intersection_three_terms(self):
        """Test intersection avec trois termes"""
        # blockchain ET sécurité ET technologie → vide
        result = self.index.intersection(['blockchain', 'sécurité', 'technologie'])
        self.assertEqual(result, [])
    
    def test_intersection_with_missing_term(self):
        """Test intersection avec terme absent"""
        result = self.index.intersection(['blockchain', 'nonexistent'])
        self.assertEqual(result, [])
    
    def test_get_df(self):
        """Test fréquence documentaire"""
        # blockchain apparaît dans 2 documents
        self.assertEqual(self.index.get_df('blockchain'), 2)
        
        # sécurité apparaît dans 2 documents
        self.assertEqual(self.index.get_df('sécurité'), 2)
        
        # terme absent
        self.assertEqual(self.index.get_df('nonexistent'), 0)
    
    def test_get_tf(self):
        """Test fréquence du terme dans le document"""
        # blockchain apparaît 1 fois dans doc 1
        self.assertEqual(self.index.get_tf(1, 'blockchain'), 1)
        
        # sécurité apparaît 1 fois dans doc 1
        self.assertEqual(self.index.get_tf(1, 'sécurité'), 1)
    
    def test_save_and_load(self):
        """Test sauvegarde et chargement"""
        filename = 'test_index.json'
        
        # Sauvegarder
        self.index.save(filename)
        
        # Charger dans un nouvel index
        new_index = InvertedIndex()
        new_index.load(filename)
        
        # Vérifier que les données sont identiques
        self.assertEqual(new_index.doc_count, self.index.doc_count)
        self.assertEqual(len(new_index.index), len(self.index.index))
        
        # Nettoyer
        import os
        os.remove(filename)

if __name__ == '__main__':
    unittest.main()
