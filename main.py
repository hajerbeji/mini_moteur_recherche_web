import os
from src.tokenizer import Tokenizer
from src.preprocessor import Preprocessor
from src.indexer import InvertedIndex
from src.retrieval import BooleanModel, VectorModel, BM25Model
from src.evaluator import Evaluator
from src.fuzzy_search import FuzzySearch
from src.query_expansion import QueryExpander
from src.advanced_ranking import AdvancedRanking
from src.analytics import Analytics
from src.clustering import DocumentClustering

def load_documents(filename):
    """Charge les documents depuis un fichier txt"""
    documents = {}
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if ':' in line:
                doc_id, content = line.split(':', 1)
                documents[int(doc_id.replace('doc', ''))] = content.strip()
    return documents

def get_source(content):
    """Détermine la source du document (Heuristique)"""
    if "(Document généré automatiquement" in content:
        return "Généré"
    return "Wikipédia/Web"

def main_with_features(documents, index, tokenizer, vector_model):
    print("\n✨ ACTIVATION DES FONCTIONNALITÉS ORIGINALES\n")
    fuzzy = FuzzySearch()
    expander = QueryExpander()

    ranking = AdvancedRanking(index)
    link_graph = {i: [] for i in range(1, len(documents) + 1)}
    ranking.calculate_pagerank(link_graph)

    analytics = Analytics()
    clustering = DocumentClustering(n_clusters=3)
    clusters = clustering.cluster_documents(documents)

    print("\n📊 Clustering automatique :")
    clustering.print_clusters(documents, clusters)

    while True:
        query = input("\n📝 Entrez votre requête : ").strip()
        if query.lower() == 'quit':
            break

        print("\n🔧 Correction de la requête...")
        corrected_query = fuzzy.correct_query(query, list(index.index.keys()), interactive=False)

        query_tokens = tokenizer.process(corrected_query)
        expanded = expander.expand_query(query_tokens)
        print(f"  Termes étendus : {[t for t in expanded[:5]]}")

        vector_results = vector_model.search(query_tokens, top_k=5)
        reranked = ranking.rerank_results(vector_results)

        print("\n--- Résultats (avec ranking avancé) ---")
        for doc_id, score in reranked:
            preview = documents[doc_id][:80] + "..."
            print(f"  Doc {doc_id} (score: {score:.4f}): {preview}")

    print("\n📊 Génération des analyses...")
    analytics.analyze_index_statistics(index)
    print("✓ Analyses complètes ! Vérifiez le dossier 'results/'")

def main():
    print("=" * 70)
    print("🔍 SYSTÈME DE RECHERCHE D'INFORMATION - Indexation Avancée")
    print("=" * 70)

    # 1. Charger les documents
    print("\n📂 Chargement des documents...")
    documents = load_documents('data/documents.txt')
    print(f"✓ {len(documents)} documents chargés")

    # 2. Prétraitement
    print("\n🔨 Prétraitement des documents...")
    tokenizer = Tokenizer()
    preprocessor = Preprocessor()
    tokenized_docs = {}

    for doc_id, content in sorted(documents.items()):
        tokens = tokenizer.process(content)
        stemmed = preprocessor.stem(tokens)
        tokenized_docs[doc_id] = stemmed
        print(f"  Doc {doc_id}: {len(stemmed)} tokens après prétraitement")

    # 3. Construction de l'index inversé
    print("\n📚 Construction de l'index inversé...")
    index = InvertedIndex()
    for doc_id, tokens in tokenized_docs.items():
        index.add_document(doc_id, tokens)

    print(f"✓ Index créé : {len(index.index)} termes uniques")
    print(f"✓ Documents traités : {index.doc_count}")

    # Créer le dossier results s'il n'existe pas
    os.makedirs('results', exist_ok=True)
    index.save('results/index_inverse.json')
    print(f"✓ Index sauvegardé dans results/index_inverse.json")

    # 4. Initialiser les modèles
    print("\n🤖 Initialisation des modèles de recherche...")
    boolean_model = BooleanModel(index)
    vector_model = VectorModel(index)

    # Calculer TF-IDF
    vector_model.calculate_tfidf()
    print("  ✓ TF-IDF calculé")

    # Construire BM25
    docs_for_bm25 = [tokenized_docs[i] for i in sorted(tokenized_docs.keys())]
    bm25_model = BM25Model(index)
    bm25_model.build(docs_for_bm25)
    print("  ✓ BM25 construit")

    # 5. Boucle de recherche interactive
    print("\n" + "=" * 70)
    print("🔎 MODE DE RECHERCHE INTERACTIF")
    print("Entrez 'quit' pour quitter le programme")
    print("=" * 70)

    # Fichier de résultats
    results_file = open('results/search_results.txt', 'w', encoding='utf-8')

    while True:
        query = input("\n📝 Entrez votre requête : ").strip()

        if query.lower() == 'quit':
            print("\nAu revoir ! 👋")
            break

        if not query:
            print("⚠️  Requête vide. Veuillez entrer une requête.")
            continue

        # Prétraiter la requête
        query_tokens = tokenizer.process(query)
        query_stemmed = preprocessor.stem(query_tokens)

        # Vérifier si on a des résultats locaux
        initial_check = vector_model.search(query_tokens, top_k=1)
        
        # --- DYNAMIC CRAWLING (NOUVEAU) ---
        if not initial_check:
            print(f"\n🌍 Aucun résultat local pour '{query}'. Tentative de récupération sur le Web...")
            from src.crawler import WikiCrawler
            crawler = WikiCrawler()
            
            # Essayer de crawler le sujet
            url, html = crawler.fetch_topic(query)
            if html:
                title, content = crawler.extract_content(html)
                clean_content = content.replace('\n', ' ').replace('\r', '')
                
                # Check doublon (très basique)
                if content not in documents.values():
                    print("  ✅ Nouveau contenu trouvé ! Indexation en cours...")
                    
                    # Ajouter au fichier
                    new_doc_id = index.doc_count + 1
                    with open('data/documents.txt', 'a', encoding='utf-8') as f:
                        f.write(f"doc{new_doc_id}:{clean_content}\n")
                    
                    # Mise à jour immédiate de l'index (Mémoire)
                    documents[new_doc_id] = clean_content
                    stemmed_content = preprocessor.stem(tokenizer.process(clean_content))
                    index.add_document(new_doc_id, stemmed_content)
                    vector_model.calculate_tfidf() # Recalcul simple
                    
                    # Mise à jour BM25
                    docs_for_bm25.append(stemmed_content)
                    bm25_model.build(docs_for_bm25)
                    
                    print(f"  ✓ Index mis à jour avec '{title}' (Doc {new_doc_id})")
                else:
                    print("  ⚠️ Document déjà existant.")
            else:
                print("  ❌ Introuvable sur le Web (Wikipédia).")
        query_tokens = tokenizer.process(query)
        query_stemmed = preprocessor.stem(query_tokens)

        print(f"\n📊 Résultats pour la requête : '{query}'")
        print(f"   Tokens stemmed : {query_stemmed}\n")

        results_file.write(f"\n{'='*70}\n")
        results_file.write(f"Requête : {query}\n")
        results_file.write(f"Tokens : {query_stemmed}\n")
        results_file.write(f"{'='*70}\n\n")

        # --- MODÈLE BOOLÉEN ---
        print("--- MODÈLE BOOLÉEN (AND) ---")
        results_file.write("MODÈLE BOOLÉEN\n")
        boolean_results = boolean_model.search(' '.join(query_stemmed))

        if boolean_results:
            for doc_id in boolean_results:
                text = documents[doc_id]
                preview = text[:80] + "..." if len(text) > 80 else text
                source = get_source(text)
                print(f"  Doc {doc_id} [{source}]: {preview}")
                results_file.write(f"  Doc {doc_id}: {text}\n")
        else:
            print("  ❌ Aucun résultat")
            results_file.write("  Aucun résultat\n")

        # --- MODÈLE VECTORIEL ---
        print("\n--- MODÈLE VECTORIEL (TF-IDF) ---")
        results_file.write("\nMODÈLE VECTORIEL (TF-IDF)\n")
        vector_results = vector_model.search(query_stemmed, top_k=5)

        if vector_results:
            for doc_id, score in vector_results:
                text = documents[doc_id]
                preview = text[:80] + "..." if len(text) > 80 else text
                source = get_source(text)
                print(f"  Doc {doc_id} (score: {score:.4f}) [{source}]: {preview}")
                results_file.write(f"  Doc {doc_id} (score: {score:.4f}): {text}\n")
        else:
            print("  ❌ Aucun résultat")
            results_file.write("  Aucun résultat\n")

        # --- MODÈLE BM25 ---
        print("\n--- MODÈLE BM25 ---")
        results_file.write("\nMODÈLE BM25\n")
        bm25_results = bm25_model.search(query_stemmed, top_k=5)

        if bm25_results:
            for idx, score in bm25_results:
                real_id = idx + 1  # docs_for_bm25 est 0-based, documents est 1-based
                text = documents[real_id]
                preview = text[:80] + "..." if len(text) > 80 else text
                source = get_source(text)
                print(f"  Doc {real_id} (score: {score:.4f}) [{source}]: {preview}")
                results_file.write(f"  Doc {real_id} (score: {score:.4f}): {text}\n")
        else:
            print("  ❌ Aucun résultat")
            results_file.write("  Aucun résultat\n")

    results_file.close()
    print("\n✓ Résultats sauvegardés dans results/search_results.txt")

def main():
    print("=" * 70)
    print("🔍 SYSTÈME DE RECHERCHE D'INFORMATION - Indexation Avancée")
    print("=" * 70)

    # 1. Charger les documents
    print("\n📂 Chargement des documents...")
    documents = load_documents('data/documents.txt')
    print(f"✓ {len(documents)} documents chargés")

    # 2. Prétraitement
    print("\n🔨 Prétraitement des documents...")
    tokenizer = Tokenizer()
    preprocessor = Preprocessor()
    tokenized_docs = {}

    for doc_id, content in sorted(documents.items()):
        tokens = tokenizer.process(content)
        stemmed = preprocessor.stem(tokens)
        tokenized_docs[doc_id] = stemmed
        print(f"  Doc {doc_id}: {len(stemmed)} tokens après prétraitement")

    # 3. Construction de l'index inversé
    print("\n📚 Construction de l'index inversé...")
    index = InvertedIndex()
    for doc_id, tokens in tokenized_docs.items():
        index.add_document(doc_id, tokens)

    print(f"✓ Index créé : {len(index.index)} termes uniques")
    print(f"✓ Documents traités : {index.doc_count}")

    # Créer le dossier results s'il n'existe pas
    os.makedirs('results', exist_ok=True)
    index.save('results/index_inverse.json')
    print(f"✓ Index sauvegardé dans results/index_inverse.json")

    # 4. Initialiser les modèles
    print("\n🤖 Initialisation des modèles de recherche...")
    boolean_model = BooleanModel(index)
    vector_model = VectorModel(index)

    # Calculer TF-IDF
    vector_model.calculate_tfidf()
    print("  ✓ TF-IDF calculé")

    # Construire BM25
    docs_for_bm25 = [tokenized_docs[i] for i in sorted(tokenized_docs.keys())]
    bm25_model = BM25Model(index)
    bm25_model.build(docs_for_bm25)
    print("  ✓ BM25 construit")

    # 5. Boucle de recherche interactive
    print("\n" + "=" * 70)
    print("🔎 MODE DE RECHERCHE INTERACTIF")
    print("Entrez 'quit' pour quitter le programme")
    print("=" * 70)

    # Fichier de résultats
    results_file = open('results/search_results.txt', 'w', encoding='utf-8')

    while True:
        query = input("\n📝 Entrez votre requête : ").strip()

        if query.lower() == 'quit':
            print("\nAu revoir ! 👋")
            break

        if not query:
            print("⚠️  Requête vide. Veuillez entrer une requête.")
            continue

        # Prétraiter la requête
        query_tokens = tokenizer.process(query)
        query_stemmed = preprocessor.stem(query_tokens)

        print(f"\n📊 Résultats pour la requête : '{query}'")
        print(f"   Tokens stemmed : {query_stemmed}\n")

        results_file.write(f"\n{'='*70}\n")
        results_file.write(f"Requête : {query}\n")
        results_file.write(f"Tokens : {query_stemmed}\n")
        results_file.write(f"{'='*70}\n\n")

        # --- MODÈLE BOOLÉEN ---
        print("--- MODÈLE BOOLÉEN (AND) ---")
        results_file.write("MODÈLE BOOLÉEN\n")
        boolean_results = boolean_model.search(' '.join(query_stemmed))

        if boolean_results:
            for doc_id in boolean_results:
                text = documents[doc_id]
                preview = text[:80] + "..." if len(text) > 80 else text
                print(f"  Doc {doc_id}: {preview}")
                results_file.write(f"  Doc {doc_id}: {text}\n")
        else:
            print("  ❌ Aucun résultat")
            results_file.write("  Aucun résultat\n")

        # --- MODÈLE VECTORIEL ---
        print("\n--- MODÈLE VECTORIEL (TF-IDF) ---")
        results_file.write("\nMODÈLE VECTORIEL (TF-IDF)\n")
        vector_results = vector_model.search(query_stemmed, top_k=5)

        if vector_results:
            for doc_id, score in vector_results:
                text = documents[doc_id]
                preview = text[:80] + "..." if len(text) > 80 else text
                print(f"  Doc {doc_id} (score: {score:.4f}): {preview}")
                results_file.write(f"  Doc {doc_id} (score: {score:.4f}): {text}\n")
        else:
            print("  ❌ Aucun résultat")
            results_file.write("  Aucun résultat\n")

        # --- MODÈLE BM25 ---
        print("\n--- MODÈLE BM25 ---")
        results_file.write("\nMODÈLE BM25\n")
        bm25_results = bm25_model.search(query_stemmed, top_k=5)

        if bm25_results:
            for idx, score in bm25_results:
                real_id = idx + 1  # docs_for_bm25 est 0-based, documents est 1-based
                text = documents[real_id]
                preview = text[:80] + "..." if len(text) > 80 else text
                print(f"  Doc {real_id} (score: {score:.4f}): {preview}")
                results_file.write(f"  Doc {real_id} (score: {score:.4f}): {text}\n")
        else:
            print("  ❌ Aucun résultat")
            results_file.write("  Aucun résultat\n")

    results_file.close()
    print("\n✓ Résultats sauvegardés dans results/search_results.txt")


if __name__ == "__main__":
    main()
