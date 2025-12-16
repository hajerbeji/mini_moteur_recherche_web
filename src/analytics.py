import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from collections import defaultdict

class Analytics:
    """Module d'analyse et de visualisation"""
    
    @staticmethod
    def analyze_index_statistics(index, output_file='results/index_statistics.png'):
        """Analyse statistique de l'index"""
        
        # Statistiques
        term_frequencies = [len(docs) for docs in index.index.values()]
        doc_lengths = list(index.doc_lengths.values())
        
        # Créer une figure avec subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Statistiques de l\'Index Inversé', fontsize=16, fontweight='bold')
        
        # 1. Distribution des fréquences des termes
        axes[0, 0].hist(term_frequencies, bins=20, color='steelblue', edgecolor='black')
        axes[0, 0].set_title('Distribution des fréquences des termes')
        axes[0, 0].set_xlabel('Fréquence des documents')
        axes[0, 0].set_ylabel('Nombre de termes')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # 2. Distribution des longueurs de documents
        axes[0, 1].hist(doc_lengths, bins=10, color='coral', edgecolor='black')
        axes[0, 1].set_title('Distribution des longueurs de documents')
        axes[0, 1].set_xlabel('Nombre de tokens')
        axes[0, 1].set_ylabel('Nombre de documents')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # 3. Top 10 des termes les plus fréquents
        sorted_terms = sorted(index.index.items(), 
                            key=lambda x: len(x), reverse=True)[:10]
        terms, freqs = zip(*sorted_terms)
        axes[1, 0].barh(list(terms), [len(f) for f in freqs], color='lightgreen', edgecolor='black')
        axes[1, 0].set_title('Top 10 des termes les plus fréquents')
        axes[1, 0].set_xlabel('Fréquence')
        axes[1, 0].invert_yaxis()
        axes[1, 0].grid(axis='x', alpha=0.3)
        
        # 4. Statistiques textuelles
        stats_text = f"""
        Statistiques d'Index
        
        Nombre de termes uniques : {len(index.index)}
        Nombre de documents : {index.doc_count}
        Longueur moyenne : {np.mean(doc_lengths):.2f} tokens
        Longueur min : {min(doc_lengths)} tokens
        Longueur max : {max(doc_lengths)} tokens
        
        Spécificité :
        Termes très fréquents : {len([f for f in term_frequencies if f > 5])}
        Termes rares (df=1) : {len([f for f in term_frequencies if f == 1])}
        """
        
        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                       verticalalignment='center')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Statistiques sauvegardées : {output_file}")
        plt.close()
    
    @staticmethod
    def plot_model_comparison(results_dict, output_file='results/model_comparison.png'):
        """Compare les performances des différents modèles"""
        
        models = list(results_dict.keys())
        metrics = results_dict[models].keys()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(metrics))
        width = 0.25
        
        for i, model in enumerate(models):
            values = [results_dict[model][metric] for metric in metrics]
            ax.bar(x + i*width, values, width, label=model)
        
        ax.set_ylabel('Score')
        ax.set_title('Comparaison des modèles de recherche')
        ax.set_xticks(x + width)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Comparaison sauvegardée : {output_file}")
        plt.close()
    
    @staticmethod
    def plot_query_performance(queries_results, output_file='results/query_performance.png'):
        """Affiche les performances pour différentes requêtes"""
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        queries = list(queries_results.keys())
        avg_scores = [np.mean(list(scores.values())) for scores in queries_results.values()]
        
        colors = ['green' if score > 0.7 else 'orange' if score > 0.4 else 'red' 
                 for score in avg_scores]
        
        bars = ax.bar(range(len(queries)), avg_scores, color=colors, edgecolor='black')
        
        ax.set_ylabel('Score moyen')
        ax.set_title('Performance par requête')
        ax.set_xticks(range(len(queries)))
        ax.set_xticklabels(queries, rotation=45, ha='right')
        ax.set_ylim([0, 1])
        ax.axhline(y=0.7, color='green', linestyle='--', label='Bon (>0.7)', alpha=0.5)
        ax.axhline(y=0.4, color='orange', linestyle='--', label='Moyen (>0.4)', alpha=0.5)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Performance sauvegardée : {output_file}")
        plt.close()

# Utilisation dans main.py
def generate_analytics(index, results):
    analytics = Analytics()
    
    # Analyser l'index
    analytics.analyze_index_statistics(index)
    
    # Comparer les modèles
    model_results = {
        'Booléen': {'Précision': 0.8, 'Rappel': 0.6, 'F1': 0.7},
        'Vectoriel': {'Précision': 0.75, 'Rappel': 0.85, 'F1': 0.8},
        'BM25': {'Précision': 0.85, 'Rappel': 0.8, 'F1': 0.825}
    }
    analytics.plot_model_comparison(model_results)
