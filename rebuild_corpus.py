"""
Script pour recréer le corpus avec des sources diversifiées
"""
from src.crawler import WikiCrawler
import os

if __name__ == "__main__":
    crawler = WikiCrawler()
    
    # 1. Backup de l'ancien corpus
    print("📦 Sauvegarde de l'ancien corpus...")
    if os.path.exists(crawler.documents_file):
        os.rename(crawler.documents_file, crawler.documents_file + '.backup')
    if os.path.exists(crawler.metadata_file):
        os.rename(crawler.metadata_file, crawler.metadata_file + '.backup')
    
    # 2. Liste ÉTENDUE de sujets Wikipedia pour atteindre 100+ documents
    topics_catalog = {
        "Tech & Science": [
             "Intelligence artificielle", "Apprentissage automatique", "Réseau de neurones artificiels",
             "Informatique quantique", "Blockchain", "Cryptomonnaie", "Cybersécurité",
             "Cloud computing", "Internet des objets", "Réalité virtuelle", "Big Data",
             "Exploration spatiale", "Astronomie", "Génétique", "CRISPR",
             "Changement climatique", "Énergie renouvelable", "Fusion nucléaire",
             "Nanotechnologie", "Robotique", "Impression 3D"
        ],
        "Histoire & Société": [
             "Seconde Guerre mondiale", "Révolution française", "Empire romain",
             "Guerre froide", "Renaissance (période historique)", "Moyen Âge",
             "Démocratie", "Mondialisation", "Économie circulaire",
             "Droits de l'homme", "Géopolitique", "Inflation",
             "Capitalisme", "Socialisme", "Révolution industrielle"
        ],
        "Culture & Arts": [
             "Cinéma", "Jazz", "Rock", "Musique classique", "Hip-hop",
             "Impressionnisme", "Surréalisme", "Art contemporain",
             "Architecture", "Photographie", "Bande dessinée",
             "Manga", "Jeux vidéo", "Esport", "Série télévisée",
             "Science-fiction", "Fantasy", "Littérature"
        ],
        "Nature & Sport": [
             "Biodiversité", "Océan", "Forêt amazonienne", "Réchauffement climatique",
             "Lion", "Aigle", "Requin", "Baleine", "Dinosaure",
             "Football", "Basketball", "Tennis", "Formule 1",
             "Jeux olympiques", "Randonnée", "Escalade", "Cyclisme"
        ],
        "Santé & Médecine": [
             "Vaccin", "Antibiotique", "Cancer", "Diabète",
             "Système immunitaire", "Neurosciences", "Psychologie",
             "Nutrition", "Médecine", "Chirurgie"
        ],
        "Économie & Business": [
             "Entrepreneuriat", "Startup", "Marketing", "Finance",
             "Bourse", "Bitcoin", "Commerce électronique",
             "Intelligence économique", "Développement durable"
        ]
    }
    
    all_topics = []
    for category in topics_catalog.values():
        all_topics.extend(category)
    
    # 3. URLs externes (quelques-unes)
    external_urls = [
        "https://www.techno-science.net/definition/2798.html",
        "https://www.futura-sciences.com/tech/definitions/informatique-algorithme-12502/",
    ]
    
    print(f"📚 Catalogue: {len(all_topics)} sujets Wiki + {len(external_urls)} URLs externes")
    print(f"📡 + Articles RSS automatiques")
    
    # 4. Lancement du crawl MULTI-SOURCES
    # Le crawler va automatiquement ajouter ~30% d'articles RSS
    print(f"\n🚀 Lancement de la collecte de 120 documents...")
    crawler.crawl(topics=all_topics, urls=external_urls, limit=120)
    
    print("\n✅ Nouveau corpus créé avec sources diversifiées!")
    print("   - Wikipedia: sujets variés")
    print("   - RSS: TechCrunch, Science Daily, Le Monde, BBC News")
    print("   - Web: sites techniques et scientifiques")
