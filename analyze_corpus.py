import re
from collections import defaultdict, Counter

def analyze_corpus():
    filepath = 'data/documents.txt'
    docs = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if ':' in line:
                doc_id, content = line.split(':', 1)
                docs[doc_id] = content.lower()
                
    print(f"Total documents: {len(docs)}")
    
    # Calculate lengths
    lengths = {doc_id: len(content.split()) for doc_id, content in docs.items()}
    print("\nDocument Lengths (words):")
    for doc_id, length in lengths.items():
        print(f"{doc_id}: {length}")
        
    # Find common terms
    term_counts = defaultdict(int)
    term_docs = defaultdict(set)
    
    for doc_id, content in docs.items():
        words = set(re.findall(r'\w+', content))
        for word in words:
            if len(word) > 4: # massive filter
                term_counts[word] += 1
                term_docs[word].add(doc_id)
                
    # Find terms present in > 1 docs
    print("\nTerms in multiple docs:")
    candidates = ['musique', 'guerre', 'rock', 'ordinateur', 'film', 'marketing', 'politique', 'art']
    for cand in candidates:
        if cand in term_docs:
            print(f"'{cand}' appears in: {term_docs[cand]}")

if __name__ == "__main__":
    analyze_corpus()
