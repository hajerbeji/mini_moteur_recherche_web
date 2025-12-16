from app import preprocessor, tokenizer, vector_model, bm25_model, documents
from run_evaluation import load_ground_truth
import pandas as pd

def debug_print():
    gt = load_ground_truth('data/ground_truth.csv')
    
    print(f"{'Query':<15} | {'Model':<6} | {'Top 5 Returned IDs'}")
    print("-" * 60)
    
    for q_id, q_data in gt.items():
        query = q_data['text']
        relevant = q_data['relevant'] # set of strings 'docX'
        relevant_nums = {int(d.replace('doc', '')) for d in relevant}
        
        q_tokens = preprocessor.stem(tokenizer.process(query))
        
        # TFIDF
        vec_res = vector_model.search(q_tokens, top_k=5)
        vec_ids = [doc_id for doc_id, _ in vec_res]
        
        # BM25
        bm_res = bm25_model.search(q_tokens, top_k=5)
        bm_ids = [idx+1 for idx, score in bm_res]
        
        print(f"{query:<15} | TFIDF  | {vec_ids}")
        print(f"{'':<15} | BM25   | {bm_ids}")
        print(f"{'':<15} | TARGET | {list(relevant_nums)}")
        print("-" * 60)

if __name__ == "__main__":
    debug_print()
