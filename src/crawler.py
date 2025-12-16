import requests
from bs4 import BeautifulSoup
import json
import os
import time
import random
import feedparser
from urllib.parse import urlparse

class WikiCrawler:
    def __init__(self, output_dir='data'):
        self.output_dir = output_dir
        self.documents_file = os.path.join(output_dir, 'documents.txt')
        self.metadata_file = os.path.join(output_dir, 'metadata.json')
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        self.headers = {
            'User-Agent': 'MiniSearchEngineBot/1.0 (Educational Project; +http://localhost)'
        }
        
        # Catalogue de sources RSS/Atom
        self.rss_sources = {
            "Tech": [
                "https://techcrunch.com/feed/",
                "https://feeds.arstechnica.com/arstechnica/index",
            ],
            "Science": [
                "https://www.sciencedaily.com/rss/all.xml",
            ],
            "News": [
                "https://www.lemonde.fr/rss/une.xml",
                "http://feeds.bbci.co.uk/news/rss.xml"
            ]
        }

    def fetch_random_article(self):
        """Récupère un article aléatoire de Wikipédia"""
        try:
            # Timeout ajouté pour éviter les blocages
            response = requests.get('https://fr.wikipedia.org/wiki/Spécial:Aléatoire', timeout=5)
            if response.status_code == 200:
                print(f"    -> Récupération réussie: {response.url}")
                return response.url, response.text
        except Exception as e:
            print(f"    -> Erreur lors de la récupération: {e}")
        return None, None

    def extract_content(self, html_or_text):
        """Extrait le contenu. Si c'est déjà du texte (cas URL generic), on renvoie tel quel."""
        # Si c'est déjà un tuple (titre, texte) retourné par fetch_url amélioré
        if isinstance(html_or_text, tuple): 
            return html_or_text

        # Sinon c'est du HTML Wiki brut
        soup = BeautifulSoup(html_or_text, 'html.parser')
        
        # Titre (Wiki specific)
        title_node = soup.find('h1', {'id': 'firstHeading'})
        title = title_node.text if title_node else "Sans titre"
        
        # Contenu (Wiki specific)
        content_div = soup.find('div', {'id': 'mw-content-text'})
        if content_div:
            paragraphs = content_div.find_all('p')
            text_content = ' '.join([p.text.strip() for p in paragraphs if p.text.strip()])
            return title, text_content
        
        return title, "Contenu non extrait"

    def crawl(self, limit=50, delay=1.0):
        """Lance le crawl pour récupérer 'limit' documents"""
        print(f"🚀 Démarrage du crawl (Objectif: {limit} documents)...")
        
        documents = {}
        metadata = {}
        
        # Charger l'existant si possible
        start_id = 1
        if os.path.exists(self.documents_file):
            print("  📂 Chargement des documents existants...")
            with open(self.documents_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if ':' in line:
                        doc_id = line.split(':', 1)[0]
                        start_id = max(start_id, int(doc_id.replace('doc', '')) + 1)
        
        count = 0
        while count < limit:
            url, html = self.fetch_random_article()
            if not html:
                continue
                
            title, content = self.extract_content(html)
            
            # Ignorer les articles trop courts ou vides
            if len(content) < 200:
                continue
                
            doc_id = f"doc{start_id + count}"
            
            # Sauvegarde en mémoire
            documents[doc_id] = content
            metadata[doc_id] = {
                'title': title,
                'url': url,
                'date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'length': len(content)
            }
            
            print(f"  [{count+1}/{limit}] Récupéré: {title} ({len(content)} carac.)")
            
            # Mode "Append" pour ne pas tout perdre en cas de crash
            with open(self.documents_file, 'a', encoding='utf-8') as f:
                # Format requis: docID: content
                clean_content = content.replace('\n', ' ').replace('\r', '') # Une ligne par doc
                f.write(f"{doc_id}:{clean_content}\n")
                
            count += 1
            time.sleep(0.1) # Politesse reduite pour aller plus vite
            
        # Sauvegarde des métadonnées finale
        # On lit l'existant si besoin pour merger, ici on écrase ou append selon besoin
        # Pour faire simple, on sauvegarde ce lot
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                try:
                    existing_meta = json.load(f)
                    existing_meta.update(metadata)
                    metadata = existing_meta
                except:
                    pass
                    
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Crawl terminé ! {count} documents ajoutés dans '{self.output_dir}'")

    def fetch_topic(self, topic):
        """Récupère un article via l'API Wikipédia (plus fiable)"""
        try:
            # Usage de l'API OpenSearch pour trouver la bonne page
            api_url = "https://fr.wikipedia.org/w/api.php"
            params = {
                "action": "opensearch",
                "search": topic,
                "limit": 1,
                "namespace": 0,
                "format": "json"
            }
            response = requests.get(api_url, params=params, headers=self.headers, timeout=5)
            data = response.json()
            
            # data format: [query, [titles], [descriptions], [urls]]
            if data and len(data) > 3 and data[3]:
                url = data[3][0]
                print(f"    -> Sujet '{topic}' trouvé: {url}")
                page_response = requests.get(url, headers=self.headers, timeout=5)
                return url, page_response.text
                
        except Exception as e:
            print(f"    -> Erreur recherche API '{topic}': {e}")
        return None, None

    def fetch_url(self, url):
        """Récupère le contenu d'une URL générique"""
        try:
            response = requests.get(url, headers=self.headers, timeout=5)
            if response.status_code == 200:
                # Extraction basique pour sites génériques
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Titre: h1 ou title
                title = soup.title.string if soup.title else "Sans titre"
                h1 = soup.find('h1')
                if h1: title = h1.text.strip()
                
                # Contenu: paragraphes, mais on essaie d'éviter les menus/footers
                # On cherche le plus grand conteneur de texte pour être plus malin
                # Pour l'instant on prend tous les <p> de longueur significative
                paragraphs = soup.find_all('p')
                text_content = ' '.join([p.text.strip() for p in paragraphs if len(p.text.strip()) > 50])
                
                if len(text_content) > 200:
                   return title, text_content
                else:
                   print(f"    -> Contenu trop court pour {url}")
                   return None, None
        except Exception as e:
            print(f"    -> Erreur URL '{url}': {e}")
        return None, None
    
    def get_source_name(self, url):
        """Détermine le nom de la source depuis l'URL"""
        if not url:
            return "Web"
        
        domain = urlparse(url).netloc.lower()
        
        # Mapping des domaines connus
        source_map = {
            'wikipedia.org': 'Wikipedia',
            'fr.wikipedia.org': 'Wikipedia',
            'en.wikipedia.org': 'Wikipedia',
            'techcrunch.com': 'TechCrunch',
            'arstechnica.com': 'Ars Technica',
            'wired.com': 'Wired',
            'sciencedaily.com': 'Science Daily',
            'phys.org': 'Phys.org',
            'lemonde.fr': 'Le Monde',
            'bbci.co.uk': 'BBC News',
            'bbc.com': 'BBC News',
            'techno-science.net': 'Techno-Science',
            'futura-sciences.com': 'Futura Sciences',
        }
        
        for key, value in source_map.items():
            if key in domain:
                return value
        
        # Fallback: utiliser le domaine principal
        parts = domain.replace('www.', '').split('.')
        if len(parts) >= 2:
            return parts[-2].capitalize()
        return "Web"
    
    def fetch_rss_feeds(self, limit=10):
        """Récupère des articles depuis les flux RSS"""
        articles = []
        all_feeds = []
        
        # Collecter tous les flux
        for category, feeds in self.rss_sources.items():
            for feed_url in feeds:
                all_feeds.append((category, feed_url))
        
        # Mélanger pour diversifier
        random.shuffle(all_feeds)
        
        for category, feed_url in all_feeds:
            if len(articles) >= limit:
                break
            
            try:
                print(f"    -> Récupération du flux RSS: {feed_url}")
                feed = feedparser.parse(feed_url)
                
                # Prendre les premiers articles du flux
                for entry in feed.entries[:3]:  # Max 3 par flux
                    if len(articles) >= limit:
                        break
                    
                    title = entry.get('title', 'Sans titre')
                    link = entry.get('link', '')
                    
                    # Essayer de récupérer le contenu
                    content = entry.get('summary', '') or entry.get('description', '')
                    
                    # Nettoyer le HTML du contenu
                    if content:
                        soup = BeautifulSoup(content, 'html.parser')
                        content = soup.get_text(separator=' ', strip=True)
                    
                    # Si le contenu est trop court, essayer de récupérer la page complète
                    if len(content) < 200 and link:
                        print(f"      -> Contenu RSS court, récupération de la page: {link}")
                        _, full_content = self.fetch_url(link)
                        if full_content:
                            content = full_content
                    
                    if len(content) >= 200:
                        articles.append({
                            'title': title,
                            'url': link,
                            'content': content,
                            'source_type': self.get_source_name(link),
                            'category': category
                        })
                        print(f"      ✓ Article ajouté: {title[:50]}... ({len(content)} carac.)")
                    
            except Exception as e:
                print(f"    -> Erreur flux RSS '{feed_url}': {e}")
        
        return articles

    def crawl(self, limit=50, delay=0.1, topics=None, urls=None):
        """
        Lance le crawl.
        - topics: liste de sujets à chercher (ex: ["Sport", "Cinéma"])
        - urls: liste d'URLs directes à scraper
        """
        print(f"🚀 Démarrage du crawl...")
        
        documents = {}
        metadata = {}
        
        # Charger l'existant
        start_id = 1
        if os.path.exists(self.documents_file):
            with open(self.documents_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if ':' in line:
                        try:
                            doc_id = line.split(':', 1)[0]
                            start_id = max(start_id, int(doc_id.replace('doc', '')) + 1)
                        except: pass
        
        count = 0
        target_items = []
        
        # Préparation de la liste des tâches
        if topics:
            target_items.extend([('topic', t) for t in topics])
        if urls:
            target_items.extend([('url', u) for u in urls])
        
        # Ajouter des articles RSS (environ 30% du corpus)
        rss_count = max(5, limit // 3)
        print(f"  📡 Récupération de {rss_count} articles depuis les flux RSS...")
        rss_articles = self.fetch_rss_feeds(limit=rss_count)
        target_items.extend([('rss', article) for article in rss_articles])
            
        # Si rien de spécifique, on fait de l'aléatoire jusqu'à limit
        # Mélange pour ne pas avoir tous les wikis puis toutes les URLs
        random.shuffle(target_items)
        
        while len(target_items) < limit and not topics and not urls:
             target_items.append(('random', None))
             
        # Limite de sécurité pour les boucles infinies
        if not target_items:
             target_items = [('random', None)] * limit

        for kind, target in target_items:
            if count >= limit and not (topics or urls): # Stop si limit atteinte en mode random
                break

            html = None
            url = None
            
            title, content = None, None
            
            if kind == 'topic':
                url, html = self.fetch_topic(target)
                if html: title, content = self.extract_content(html)
            elif kind == 'url':
                # fetch_url retourne déjà (title, content) maintenant
                res = self.fetch_url(target)
                if res and res[1]: 
                    url = target
                    title, content = res
            elif kind == 'rss':
                # target est déjà un dict avec title, url, content, source_type
                article = target
                title = article['title']
                url = article['url']
                content = article['content']
            else:
                url, html = self.fetch_random_article()
                if html: title, content = self.extract_content(html)
                
            if not title or not content:
                continue
            
            if len(content) < 200:
                continue
                
            doc_id = f"doc{start_id + count}"
            
            print(f"  [{count+1}] Sauvegardé: {title} ({len(content)} carac.) [{kind}]")
            
            # Sauvegarde métadonnées en mémoire
            source_type = self.get_source_name(url) if url else "Généré"
            metadata[doc_id] = {
                'title': title,
                'url': url,
                'source_type': source_type,
                'date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'length': len(content)
            }
            
            with open(self.documents_file, 'a', encoding='utf-8') as f:
                clean_content = content.replace('\n', ' ').replace('\r', '')
                f.write(f"{doc_id}:{clean_content}\n")
                
            count += 1
            time.sleep(delay)
            
        # Sauvegarde METADATA sur le disque
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r', encoding='utf-8') as f:
                try:
                    existing = json.load(f)
                    existing.update(metadata)
                    metadata = existing
                except: pass
                
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Terminé. {count} documents ajoutés.")


if __name__ == "__main__":
    crawler = WikiCrawler()
    
    # 1. Reset des fichiers pour repartir sur une base propre et "riche"
    print("🧹 Nettoyage de l'ancien corpus...")
    if os.path.exists(crawler.documents_file):
        os.remove(crawler.documents_file)
    if os.path.exists(crawler.metadata_file):
        os.remove(crawler.metadata_file)
        
    # 2. Liste MASSIVE et DIVERSIFIÉE de thèmes
    # 2. Liste de thèmes Wikipédia
    # 2. Liste MASSIVE et DIVERSIFIÉE de thèmes (Restaurée)
    topics_catalog = {
        "Tech & Science": [
             "Intelligence artificielle", "Apprentissage automatique", "Réseau de neurones artificiels", 
             "Informatique quantique", "Blockchain", "Cryptomonnaie", "Internet des objets", 
             "Réalité virtuelle", "Big Data", "Cybersécurité", "Cloud computing", "Exploration spatiale",
             "Astronomie", "Génétique", "Changement climatique", "Énergie renouvelable", "Fusion nucléaire"
        ],
        "Histoire & Société": [
             "Seconde Guerre mondiale", "Révolution française", "Empire romain", "Guerre froide",
             "Moyen Âge", "Renaissance (période historique)", "Droit de l'homme", "Démocratie",
             "Mondialisation", "Économie circulaire", "Inflation", "Géopolitique"
        ],
        "Culture & Arts": [
             "Cinéma", "Science-fiction", "Série télévisée", "Jazz", "Rock", "Musique classique",
             "Impressionnisme", "Surréalisme", "Architecture", "Photographie", "Bande dessinée",
             "Manga", "Jeux vidéo", "Esport"
        ],
        "Nature & Sport": [
             "Biodiversité", "Océan", "Forêt amazonienne", "Lion", "Aigle", "Requin",
             "Football", "Basketball", "Tennis", "Jeux olympiques", "Formule 1", "Randonnée"
        ]
    }
    all_topics = []
    for category in topics_catalog.values():
        all_topics.extend(category)

    # 3. Liste d'URLs externes (Hors Wikipédia) pour diversifier
    # On choisit des articles techniques ou d'actualité accessibles
    external_urls = [
        "https://www.techno-science.net/definition/2798.html", # Big Data
        "https://www.techno-science.net/definition/6514.html", # IA
        "https://www.futura-sciences.com/tech/definitions/internet-web-12503/", # Web
        "https://www.futura-sciences.com/tech/definitions/informatique-algorithme-12502/", # Algorithme
        "https://www.lemonde.fr/pixels/article/2023/12/08/intelligence-artificielle-l-ue-parvient-a-un-accord-historique_6204739_4408996.html" # Actu IA
    ]

    print(f"📚 Catalogue chargé: {len(all_topics)} sujets Wiki + {len(external_urls)} URLs externes.")
    
    # 4. Lancement du crawl MULTI-SOURCES
    # On mixe les sujets Wikipédia et les URLs directes
    crawler.crawl(topics=all_topics, urls=external_urls, limit=80)
