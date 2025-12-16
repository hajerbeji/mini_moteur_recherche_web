class QueryExpander:
    """Expanse une requête avec des synonymes et termes associés"""
    
    def __init__(self):
        # Base de connaissances simple (thésaurus)
        self.thesaurus = {
            'blockchain': ['registre', 'chaîne de blocs', 'distributed ledger'],
            'sécurité': ['protection', 'chiffrement', 'cryptographie', 'confiance'],
            'transaction': ['paiement', 'transfert', 'échange'],
            'cryptographie': ['chiffrement', 'clés', 'algorithme'],
            'bitcoin': ['cryptomonnaie', 'monnaie numérique', 'blockchain'],
            'contrat': ['accord', 'engagement', 'intelligent contract'],
        }
    
    def expand_query(self, query_tokens, expansion_level=1):
        """
        Expanse la requête avec des termes associés
        
        Args:
            query_tokens: Liste de tokens
            expansion_level: Nombre de niveaux d'expansion (1 ou 2)
        
        Returns:
            Liste étendue de tokens avec poids
        """
        expanded = {}
        
        # Ajouter les termes originaux avec poids 1.0
        for token in query_tokens:
            expanded[token] = 1.0
        
        # Ajouter les synonymes avec poids réduit
        for token in query_tokens:
            if token in self.thesaurus:
                synonyms = self.thesaurus[token]
                for syn in synonyms[:expansion_level]:
                    # Poids réduit pour les termes étendus
                    expanded[syn] = expanded.get(syn, 0) + 0.5
        
        return sorted(expanded.items(), key=lambda x: x, reverse=True)
    
    def add_domain_knowledge(self, domain_thesaurus):
        """Ajoute un thésaurus personnalisé pour un domaine"""
        self.thesaurus.update(domain_thesaurus)
    
    def print_expansion(self, original_query, expanded_terms):
        """Affiche l'expansion de la requête"""
        print(f"\n📚 Expansion de requête")
        print(f"  Requête originale : {' '.join(original_query)}")
        print(f"  Termes étendus :")
        for term, weight in expanded_terms:
            if term in original_query:
                print(f"    • {term} (original, poids: {weight:.1f})")
            else:
                print(f"    • {term} (suggéré, poids: {weight:.1f})")

# Intégration dans main.py
def demo_query_expansion():
    expander = QueryExpander()
    
    # Ajouter un thésaurus personnalisé
    custom_thesaurus = {
        'finance': ['économie', 'argent', 'investissement'],
        'technologie': ['informatique', 'numérique', 'données']
    }
    expander.add_domain_knowledge(custom_thesaurus)
    
    # Tester l'expansion
    query = ['blockchain', 'sécurité']
    expanded = expander.expand_query(query, expansion_level=2)
    expander.print_expansion(query, expanded)
