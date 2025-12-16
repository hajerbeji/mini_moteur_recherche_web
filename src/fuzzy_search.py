from difflib import SequenceMatcher
import numpy as np

class FuzzySearch:
    """Corrige les requêtes mal orthographiées"""
    
    @staticmethod
    def levenshtein_distance(s1, s2):
        """Calcule la distance de Levenshtein entre deux chaînes"""
        if len(s1) < len(s2):
            return FuzzySearch.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    @staticmethod
    def find_similar(word, candidates, threshold=0.8):
        """Trouve le mot similaire le plus proche"""
        best_match = None
        best_score = threshold
        
        for candidate in candidates:
            # Utiliser la distance de Levenshtein normalisée
            distance = FuzzySearch.levenshtein_distance(word, candidate)
            max_len = max(len(word), len(candidate))
            similarity = 1 - (distance / max_len)
            
            if similarity > best_score:
                best_score = similarity
                best_match = candidate
        
        return best_match, best_score
    
    def correct_query(self, query, index_terms, interactive=True):
        """
        Corrige la requête basée sur les termes de l'index
        
        Args:
            query: Chaîne de requête
            index_terms: Liste des termes de l'index
            interactive: Si True, demande confirmation à l'utilisateur
        
        Returns:
            Requête corrigée
        """
        words = query.split()
        corrected = []
        corrections = {}
        
        for word in words:
            if word in index_terms:
                corrected.append(word)
            else:
                match, score = self.find_similar(word, index_terms, threshold=0.75)
                
                if match:
                    if interactive:
                        response = input(f"Avez-vous voulu dire '{match}' au lieu de '{word}'? (y/n) : ")
                        if response.lower() == 'y':
                            corrected.append(match)
                            corrections[word] = match
                        else:
                            corrected.append(word)
                    else:
                        corrected.append(match)
                        corrections[word] = match
                else:
                    corrected.append(word)
        
        print(f"  Corrections appliquées : {corrections if corrections else 'aucune'}")
        return ' '.join(corrected)

# Intégration dans main.py
def demo_fuzzy_search():
    fuzzy = FuzzySearch()
    
    index_terms = ['blockchain', 'sécurité', 'transaction', 'cryptographie']
    
    # Test 1: Faute de frappe
    query = "blockchaine securite"
    corrected = fuzzy.correct_query(query, index_terms, interactive=False)
    print(f"Requête originale : {query}")
    print(f"Requête corrigée : {corrected}")
    
    # Test 2: Mot manquant partiellement
    query2 = "criptografy"
    corrected2 = fuzzy.correct_query(query2, index_terms, interactive=False)
    print(f"\nRequête originale : {query2}")
    print(f"Requête corrigée : {corrected2}")
