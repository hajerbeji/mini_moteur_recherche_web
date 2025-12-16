from nltk.stem.snowball import SnowballStemmer

class Preprocessor:
    """Classe pour prétraiter le texte (stemming, normalisation)"""
    
    def __init__(self, language='french'):
        self.stemmer = SnowballStemmer(language=language)
    
    def stem(self, tokens):
        """
        Applique le stemming (racinisation).
        Exemple: économiquement -> econom
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def normalize(self, text):
        """Normalise le texte complet"""
        from tokenizer import Tokenizer
        tokenizer = Tokenizer()
        tokens = tokenizer.process(text)
        stemmed = self.stem(tokens)
        return stemmed
