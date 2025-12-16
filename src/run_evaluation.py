import csv
from indexer import InvertedIndex
from tokenizer import Tokenizer
from preprocessor import Preprocessor
from retrieval import BooleanModel, VectorModel, BM25Model
from evaluator import Evaluator
import pandas as pd

def load_ground_truth(filename):
    gt = {}
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt[row['query_id']] = {
                'text': row['query_text'],
                'relevant': set(row['relevant_doc_ids'].split())
            }
    return gt

def load_documents(filename):
    documents = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' in line:
                doc_id, content = line.split(':', 1)
                documents[doc_id] = content.strip()
    return documents

def main():
    print("Chargement des données...")
    documents = load_documents('data/documents.txt')
    ground_truth = load_ground_truth('data/ground_truth.csv')
    
    # Init modules
    tokenizer = Tokenizer()
    preprocessor = Preprocessor()
    index = InvertedIndex()
    
    # Indexing
    print("Indexation en cours...")
    for doc_id, content in documents.items():
        tokens = tokenizer.process(content)
        stemmed = preprocessor.stem(tokens)
        index.add_document(int(doc_id.replace('doc', '')), stemmed)
        
    vector_model = VectorModel(index)
    vector_model.calculate_tfidf()
    # BM25 model (needs list of tokenized docs in order)
    # Build tokenized docs dict same as in app.py
    tokenized_docs = {}
    for doc_id, content in documents.items():
        tokens = tokenizer.process(content)
        tokenized_docs[int(doc_id.replace('doc', ''))] = preprocessor.stem(tokens)
    # Ensure ordering by doc id
    ordered_docs = [tokenized_docs[i] for i in sorted(tokenized_docs.keys())]
    bm25_model = BM25Model(index)
    bm25_model.build(ordered_docs)
    
    # Evaluation
    results = []
    
    print("\nLancement de l'évaluation...")
    for q_id, q_data in ground_truth.items():
        query = q_data['text']
        relevant_docs = {int(d.replace('doc', '')) for d in q_data['relevant']}
        
        # Process query
        q_tokens = preprocessor.stem(tokenizer.process(query))
        
        # Search (Vector Model)
        retrieved_vec = vector_model.search(q_tokens, top_k=10)
        retrieved_vec_ids = [doc_id for doc_id, _ in retrieved_vec]
        # Search (BM25 Model) – bm25 returns (idx, score) where idx is zero‑based
        retrieved_bm25 = bm25_model.search(q_tokens, top_k=10)
        retrieved_bm25_ids = [idx + 1 for idx, _ in retrieved_bm25]

        # Metrics for Vector Model
        p_at_5_tfidf = Evaluator.precision_at_k(retrieved_vec_ids, relevant_docs, 5)
        r_at_5_tfidf = Evaluator.recall_at_k(retrieved_vec_ids, relevant_docs, 5)
        f1_tfidf = Evaluator.f1_score(p_at_5_tfidf, r_at_5_tfidf)
        ap_tfidf = Evaluator.mean_average_precision(retrieved_vec, relevant_docs, k=10)
        mrr_tfidf = Evaluator.mean_reciprocal_rank(retrieved_vec, relevant_docs)

        # Metrics for BM25 Model
        p_at_5_bm25 = Evaluator.precision_at_k(retrieved_bm25_ids, relevant_docs, 5)
        r_at_5_bm25 = Evaluator.recall_at_k(retrieved_bm25_ids, relevant_docs, 5)
        f1_bm25 = Evaluator.f1_score(p_at_5_bm25, r_at_5_bm25)
        # Convert bm25 results to (doc_id, score) with real doc ids
        bm25_results_with_ids = [(idx + 1, score) for idx, score in retrieved_bm25]
        ap_bm25 = Evaluator.mean_average_precision(bm25_results_with_ids, relevant_docs, k=10)
        mrr_bm25 = Evaluator.mean_reciprocal_rank(bm25_results_with_ids, relevant_docs)

        results.append({
            'Query ID': q_id,
            'Query': query,
            'P@5_TFIDF': round(p_at_5_tfidf, 4),
            'R@5_TFIDF': round(r_at_5_tfidf, 4),
            'F1_TFIDF': round(f1_tfidf, 4),
            'MAP_TFIDF': round(ap_tfidf, 4),
            'MRR_TFIDF': round(mrr_tfidf, 4),
            'P@5_BM25': round(p_at_5_bm25, 4),
            'R@5_BM25': round(r_at_5_bm25, 4),
            'F1_BM25': round(f1_bm25, 4),
            'MAP_BM25': round(ap_bm25, 4),
            'MRR_BM25': round(mrr_bm25, 4)
        })
        
    # Display results
    df = pd.DataFrame(results)
    print("\n--- RÉSULTATS D'ÉVALUATION (Vector Model) ---")
    print(df.to_string(index=False))
    
    # Save report
    df.to_csv('results/evaluation_report.csv', index=False)
    print("\nRapport sauvegardé dans results/evaluation_report.csv")

if __name__ == "__main__":
    main()
