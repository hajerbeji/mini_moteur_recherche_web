import matplotlib.pyplot as plt
import os
import pandas as pd
import numpy as np
from app import load_documents, tokenizer, preprocessor, vector_model, bm25_model, documents
from evaluator import Evaluator

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
GROUND_TRUTH_FILE = os.path.join(DATA_DIR, 'ground_truth.csv')

if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR)

def load_ground_truth(filename):
    gt = {}
    if os.path.exists(filename):
        df = pd.read_csv(filename)
        for _, row in df.iterrows():
            query = str(row['query_text'])
            relevant_str = str(row['relevant_doc_ids'])
            if pd.isna(relevant_str) or not relevant_str:
                continue
            # Format: doc2;doc8 -> [2, 8]
            doc_ids = []
            for item in relevant_str.split():
                clean_item = item.strip().replace('doc', '')
                if clean_item.isdigit():
                    doc_ids.append(int(clean_item))
            if doc_ids:
                gt[query] = doc_ids
    return gt

def compute_interpolated_precisions(model_results_fn, gt, recall_levels):
    """Computes averaged interpolated precisions for a given model search function."""
    all_precisions = []

    for query, relevant_docs in gt.items():
        # Run search
        query_tokens = preprocessor.stem(tokenizer.process(query))
        # Get deep results, model_results_fn should return [(doc_id, score), ...] or equivalent usable by Evaluator
        # For our usage: vector_model.search returns [(id, score)], bm25_model.search return [(idx, score)]
        # We need to handle this distinction inside the loop or pass a wrapper.
        # To simplify, we'll do the search inside the main loop or pass a normalized list of IDs.
        pass 
    return []

def get_interpolated_precision_for_query(retrieved_ids, relevant_docs, recall_levels):
    points = []
    for k in range(1, len(retrieved_ids) + 1):
        p = Evaluator.precision_at_k(retrieved_ids, relevant_docs, k)
        r = Evaluator.recall_at_k(retrieved_ids, relevant_docs, k)
        points.append((r, p))
    
    interp_p = []
    for r_target in recall_levels:
        max_p = 0
        for r, p in points:
            if r >= r_target:
                max_p = max(max_p, p)
        if r_target == 0 and not points: max_p = 0 
        interp_p.append(max_p)
    return interp_p

def generate_pr_curve():
    print("📊 Génération des courbes Précision-Rappel (Comparaison)...")
    
    gt = load_ground_truth(GROUND_TRUTH_FILE)
    if not gt:
        print("❌ Pas de vérité terrain trouvée.")
        return

    recall_levels = np.linspace(0.0, 1.0, 11)
    
    tfidf_precisions_all = []
    bm25_precisions_all = []

    for query, relevant_docs in gt.items():
        query_tokens = preprocessor.stem(tokenizer.process(query))
        
        # --- TF-IDF ---
        v_results = vector_model.search(query_tokens, top_k=50)
        v_ids = [doc_id for doc_id, _ in v_results]
        tfidf_precisions_all.append(get_interpolated_precision_for_query(v_ids, relevant_docs, recall_levels))
        
        # --- BM25 ---
        b_results = bm25_model.search(query_tokens, top_k=50)
        # bm25 returns (index, score), we need doc_id = index + 1
        b_ids = [idx + 1 for idx, _ in b_results]
        bm25_precisions_all.append(get_interpolated_precision_for_query(b_ids, relevant_docs, recall_levels))

    # Average
    avg_tfidf = np.mean(tfidf_precisions_all, axis=0) if tfidf_precisions_all else np.zeros(11)
    avg_bm25 = np.mean(bm25_precisions_all, axis=0) if bm25_precisions_all else np.zeros(11)

    # Plot with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Subplot 1: TF-IDF
    ax1.plot(recall_levels, avg_tfidf, marker='o', linestyle='-', color='#3498db', label=f'MAP={np.mean(avg_tfidf):.4f}')
    ax1.fill_between(recall_levels, avg_tfidf, alpha=0.1, color='#3498db')
    ax1.set_title('TF-IDF (Vectoriel)')
    ax1.set_xlabel('Rappel')
    ax1.set_ylabel('Précision')
    ax1.set_ylim([0, 1.1])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    
    # Subplot 2: BM25
    ax2.plot(recall_levels, avg_bm25, marker='s', linestyle='--', color='#9b59b6', label=f'MAP={np.mean(avg_bm25):.4f}')
    ax2.fill_between(recall_levels, avg_bm25, alpha=0.05, color='#9b59b6')
    ax2.set_title('BM25 (Probabiliste)')
    ax2.set_xlabel('Rappel')
    ax2.set_ylabel('Précision')
    ax2.set_ylim([0, 1.1])
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    plt.suptitle('Comparaison des Modèles : Courbes Rappel-Précision', fontsize=16)
    plt.tight_layout()
    
    output_path = os.path.join(STATIC_DIR, 'pr_curve.png')
    plt.savefig(output_path)
    print(f"✅ Courbe sauvegardée dans : {output_path}")
    plt.close()

    # --- Generate Precision at K Plot ---
    print("📊 Génération de la courbe Précision @ K...")
    k_values = [1, 3, 5, 10]
    p_k_tfidf = []
    p_k_bm25 = []

    for k in k_values:
        p_tfidf_k = []
        p_bm25_k = []
        for query, relevant_docs in gt.items():
            q_token = preprocessor.stem(tokenizer.process(query))
            
            # TFIDF
            v_res = vector_model.search(q_token, top_k=k)
            v_ids = [doc_id for doc_id, _ in v_res]
            p_tfidf_k.append(Evaluator.precision_at_k(v_ids, relevant_docs, k))
            
            # BM25
            b_res = bm25_model.search(q_token, top_k=k)
            b_ids = [idx+1 for idx, _ in b_res]
            p_bm25_k.append(Evaluator.precision_at_k(b_ids, relevant_docs, k))
            
        p_k_tfidf.append(np.mean(p_tfidf_k))
        p_k_bm25.append(np.mean(p_bm25_k))

    plt.figure(figsize=(8, 6))
    plt.plot(k_values, p_k_tfidf, marker='o', linestyle='-', color='#3498db', label='TF-IDF')
    plt.plot(k_values, p_k_bm25, marker='s', linestyle='--', color='#9b59b6', label='BM25')
    
    plt.title('Précision Moyenne à K (P@K)')
    plt.xlabel('k (Nombre de documents retrouvés)')
    plt.ylabel('Précision Moyenne')
    plt.xticks(k_values)
    plt.ylim([0, 1.1])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    output_path_pk = os.path.join(STATIC_DIR, 'precision_at_k.png')
    plt.savefig(output_path_pk)
    print(f"✅ Courbe P@K sauvegardée dans : {output_path_pk}")

if __name__ == "__main__":
    generate_pr_curve()

