from app import preprocessor, tokenizer, vector_model, bm25_model
import sys

queries = {
    1: "musique", 2: "guerre", 3: "politique", 4: "rock", 5: "cinéma",
    6: "internet", 7: "ordinateur", 8: "art", 9: "france", 10: "science"
}

def run():
    print("QID,Query,Top_TFIDF,Top_BM25")
    for qid, q in queries.items():
        tokens = preprocessor.stem(tokenizer.process(q))
        
        # TFIDF
        vec_res = vector_model.search(tokens, top_k=3)
        vec_ids = [str(d) for d, _ in vec_res]
        
        # BM25
        bm_res = bm25_model.search(tokens, top_k=3)
        bm_ids = [str(i+1) for i, _ in bm_res]
        
        print(f"{qid},{q},{' '.join(vec_ids)},{' '.join(bm_ids)}")

if __name__ == "__main__":
    run()
