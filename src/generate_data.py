import random

def generate_documents(current_count, target_count=50):
    topics = [
        "L'intelligence artificielle transforme l'industrie.",
        "Le Bitcoin et la blockchain révolutionnent la finance.",
        "La cybersécurité est cruciale pour les données personnelles.",
        "Les réseaux de neurones imitent le cerveau humain.",
        "Le Big Data permet d'analyser des tendances massives.",
        "Le Cloud Computing offre une puissance de calcul flexible.",
        "L'internet des objets connecte les appareils du quotidien.",
        "La 5G promet des débits ultra-rapides pour les mobiles.",
        "La réalité virtuelle immerge l'utilisateur dans un monde 3D.",
        "L'informatique quantique va briser les codes actuels."
    ]
    
    with open('data/documents.txt', 'a', encoding='utf-8') as f:
        for i in range(current_count + 1, target_count + 1):
            content = random.choice(topics) + f" (Document généré automatiquement n°{i})"
            f.write(f"doc{i}: {content}\n")
    
    print(f"Généré {target_count - current_count} documents.")

if __name__ == "__main__":
    # Check current count
    count = 0
    try:
        with open('data/documents.txt', 'r', encoding='utf-8') as f:
            count = sum(1 for line in f if ':' in line)
    except FileNotFoundError:
        pass
        
    print(f"Documents actuels: {count}")
    if count < 50:
        generate_documents(count, 50)
    else:
        print("Quota déjà atteint.")
