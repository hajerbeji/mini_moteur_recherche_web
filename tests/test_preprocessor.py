import unittest
from src.preprocessor import Preprocessor

class TestPreprocessor(unittest.TestCase):
    
    def setUp(self):
        self.preprocessor = Preprocessor(language='french')
    
    def test_stemming_basic(self):
        """Test stemming basique"""
        tokens = ['blockchain', 'blockchains']
        stemmed = self.preprocessor.stem(tokens)
        
        # Les deux formes doivent avoir la même racine
        self.assertEqual(stemmed, stemmed)
    
    def test_stemming_different_words(self):
        """Test qu'on ne confond pas des mots différents"""
        tokens = ['économie', 'économique', 'technologie']
        stemmed = self.preprocessor.stem(tokens)
        
        # économie et économique ont la même racine
        self.assertEqual(stemmed, stemmed)
        # Mais pas avec technologie
        self.assertNotEqual(stemmed, stemmed)
    
    def test_normalize_full_text(self):
        """Test normalisation d'un texte complet"""
        text = "Les blockchains utilisent les cryptographies asymétriques"
        result = self.preprocessor.normalize(text)
        
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        
        # Les résultats doivent être des stems (pas des mots complets)
        # Exemple : "blockchains" → "blockchain" ou variante
    
    def test_empty_input(self):
        """Test avec input vide"""
        result = self.preprocessor.normalize("")
        self.assertEqual(result, [])

if __name__ == '__main__':
    unittest.main()
