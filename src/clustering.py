from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

class DocumentClustering:
    """Clustering des documents par similarité"""
    
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.vectorizer = TfidfVectorizer(max_features=100) # 'french' unsupported by default in sklearn
        self.clusters = None
        self.labels = None
    
    def cluster_documents(self, documents):
        """
        Regroupe les documents par similarité
        
        Args:
            documents: Dict {doc_id: content}
        
        Returns:
            Dict {cluster_id: [doc_ids]}
        """
        docs_text = [documents[doc_id] for doc_id in sorted(documents.keys())]
        doc_ids = sorted(documents.keys())
        
        # Créer la matrice TF-IDF
        tfidf_matrix = self.vectorizer.fit_transform(docs_text)
        
        # Clustering K-means
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        self.labels = kmeans.fit_predict(tfidf_matrix)
        
        # Créer les clusters
        clusters = {}
        for cluster_id in range(self.n_clusters):
            clusters[cluster_id] = [doc_ids[i] for i in range(len(doc_ids)) 
                                   if self.labels[i] == cluster_id]
        
        return clusters
    
    def print_clusters(self, documents, clusters):
        """Affiche les clusters de manière lisible"""
        for cluster_id, doc_ids in clusters.items():
            print(f"\n🔹 CLUSTER {cluster_id + 1} ({len(doc_ids)} documents)")
            print("-" * 60)
            for doc_id in doc_ids:
                preview = documents[doc_id][:100] + "..." if len(documents[doc_id]) > 100 else documents[doc_id]
                print(f"  Doc {doc_id}: {preview}")

# Utilisation
def demo_clustering(documents):
    print("\n" + "=" * 70)
    print("🔍 CLUSTERING AUTOMATIQUE DE DOCUMENTS")
    print("=" * 70)
    
    clustering = DocumentClustering(n_clusters=3)
    clusters = clustering.cluster_documents(documents)
    clustering.print_clusters(documents, clusters)
