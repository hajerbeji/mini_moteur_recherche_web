import unittest
from src.tokenizer import Tokenizer

class TestTokenizer(unittest.TestCase):
    
    def setUp(self):
        """Initialisation avant chaque test"""
        self.tokenizer = Tokenizer(language='french')
    
    def test_tokenize_basic(self):
        """Test tokenisation basique"""
        text = "Bonjour le monde"
        tokens = self.tokenizer.tokenize(text)
        
        self.assertEqual(len(tokens), 3)
        self.assertIn('bonjour', tokens)
        self.assertIn('monde', tokens)
    
    def test_tokenize_special_chars(self):
        """Test suppression des caractères spéciaux"""
        text = "Hello, world! How are you?"
        tokens = self.tokenizer.tokenize(text)
        
        # Les virgules et points d'exclamation sont supprimés
        self.assertNotIn('hello,', tokens)
        self.assertNotIn('world!', tokens)
    
    def test_tokenize_lowercase(self):
        """Test conversion en minuscules"""
        text = "HELLO World"
        tokens = self.tokenizer.tokenize(text)
        
        self.assertIn('hello', tokens)
        self.assertIn('world', tokens)
    
    def test_remove_stopwords(self):
        """Test suppression des mots vides"""
        tokens = ['blockchain', 'le', 'de', 'technologie']
        filtered = self.tokenizer.remove_stopwords(tokens)
        
        self.assertIn('blockchain', filtered)
        self.assertIn('technologie', filtered)
        self.assertNotIn('le', filtered)
        self.assertNotIn('de', filtered)
    
    def test_process_pipeline(self):
        """Test pipeline complet"""
        text = "La blockchain est une technologie révolutionnaire!"
        result = self.tokenizer.process(text)
        
        # Vérifier que c'est une liste de tokens
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        
        # Vérifier qu'il n'y a pas de stopwords
        for token in result:
            self.assertNotIn(token, ['la', 'est', 'une'])
    
    def test_empty_string(self):
        """Test avec chaîne vide"""
        result = self.tokenizer.process("")
        self.assertEqual(result, [])
    
    def test_only_stopwords(self):
        """Test avec que des stopwords"""
        text = "le de la les"
        result = self.tokenizer.process(text)
        self.assertEqual(result, [])
    
    def test_accented_characters(self):
        """Test avec caractères accentués"""
        text = "cryptographie économique"
        tokens = self.tokenizer.tokenize(text)
        
        self.assertIn('cryptographie', tokens)
        self.assertIn('économique', tokens)

if __name__ == '__main__':
    unittest.main()
