import re
import nltk
from nltk.corpus import stopwords

# Télécharger les ressources NLTK une seule fois
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class Tokenizer:
    """Classe pour tokeniser et nettoyer le texte"""
    
    def __init__(self, language='french'):
        self.language = language
        self.stop_words = set(stopwords.words(language))
    
    def tokenize(self, text):
        """
        Tokenise le texte en extrayant les termes.
        Complexité : O(n) où n = longueur du texte
        """
        # Convertir en minuscules
        text = text.lower()
        # Supprimer les caractères spéciaux, garder lettres et espaces
        text = re.sub(r'[^a-zàâäéèêëïîôùûüœæ\s]', ' ', text)
        # Découper par espaces
        tokens = text.split()
        return tokens
    
    def remove_stopwords(self, tokens):
        """Supprime les mots vides"""
        return [t for t in tokens if t not in self.stop_words]
    
    def process(self, text):
        """Applique le pipeline complet de tokenisation"""
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        return tokens

# Test
if __name__ == "__main__":
    tokenizer = Tokenizer()
    text = "La recherche d'information est un domaine de l'informatique"
    tokens = tokenizer.process(text)
    print(f"Tokens: {tokens}")
