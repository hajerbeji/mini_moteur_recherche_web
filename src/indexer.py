import json
import math
from collections import defaultdict

class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(list)
        self.doc_count = 0
        self.doc_lengths = {}
        self.term_frequencies = defaultdict(lambda: defaultdict(int))
    
    def add_document(self, doc_id, tokens):
        """Ajoute un document à l'index"""
        self.doc_count = max(self.doc_count, doc_id + 1)
        self.doc_lengths[doc_id] = len(tokens)
        
        for token in tokens:
            if doc_id not in self.index[token]:
                self.index[token].append(doc_id)
            self.term_frequencies[doc_id][token] += 1
    
    def intersection(self, term_list):
        """Intersecte les listes inversées"""
        if not term_list:
            return []
        
        lists = [sorted(self.index.get(term, [])) for term in term_list]
        result = lists
        
        for lst in lists[1:]:
            result = self._intersect_two(result, lst)
        
        return result
    
    @staticmethod
    def _intersect_two(list1, list2):
        """Intersecte deux listes triées"""
        i, j = 0, 0
        result = []
        
        while i < len(list1) and j < len(list2):
            if list1[i] == list2[j]:
                result.append(list1[i])
                i += 1
                j += 1
            elif list1[i] < list2[j]:
                i += 1
            else:
                j += 1
        
        return result
    
    def get_df(self, term):
        """Retourne la fréquence documentaire"""
        return len(self.index.get(term, []))
    
    def get_tf(self, doc_id, term):
        """Retourne la fréquence du terme dans le document"""
        return self.term_frequencies[doc_id].get(term, 0)
    
    def save(self, filename):
        """Sauvegarde l'index en JSON"""
        data = {
            'index': {k: v for k, v in self.index.items()},
            'doc_count': self.doc_count,
            'doc_lengths': self.doc_lengths
        }
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self, filename):
        """Charge l'index depuis JSON"""
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.index = defaultdict(list, {k: v for k, v in data['index'].items()})
        self.doc_count = data['doc_count']
        self.doc_lengths = data['doc_lengths']
