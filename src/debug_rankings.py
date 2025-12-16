from app import preprocessor, tokenizer, vector_model, bm25_model
from run_evaluation import load_ground_truth
import os

def debug_print():
    # Helper to clean text for printing
    def clean(t): return str(t).encode('ascii', 'ignore').decode('ascii')
    
    gt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'ground_truth.csv')
    gt = load_ground_truth(gt_path)
    
    print(f"{'Query':<15} | {'Model':<6} | {'Top 5 Returned IDs'}")
    print("-" * 60)
    
    for q_id, q_data in gt.items():
        query = q_data['text']
        relevant = q_data['relevant'] # set of strings 'docX' (converted to set?)
        # load_ground_truth returns 'relevant' as set of str "docX" or just IDs?
        # Check run_evaluation.load_ground_truth:
        # 'relevant': set(row['relevant_doc_ids'].split()) -> e.g. {'doc1', 'doc2'}
        
        # We need doc ints for comparison with model output
        try:
           relevant_nums = {int(d.replace('doc', '')) for d in relevant}
        except:
           relevant_nums = relevant
        
        q_tokens = preprocessor.stem(tokenizer.process(query))
        
        # TFIDF
        vec_res = vector_model.search(q_tokens, top_k=5)
        vec_ids = [doc_id for doc_id, _ in vec_res]
        
        # BM25
        bm_res = bm25_model.search(q_tokens, top_k=5)
        bm_ids = [idx+1 for idx, score in bm_res]
        
        print(f"{clean(query):<15} | TFIDF  | {vec_ids}")
        print(f"{'':<15} | BM25   | {bm_ids}")
        print(f"{'':<15} | TARGET | {list(relevant_nums)}")
        print("-" * 60)

if __name__ == "__main__":
    debug_print()
