import nltk
import pandas as pd
import csv 
import re
from collections import Counter
from nltk.sentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt


# Lire le fichier Excel
# Là on prend les meme tweets du fichier TextBlob que j'ai choisi comme réf
# dans le but pour comparer enfin les meme tweets
# Car dans autre méthods de lematization on peut avoir des tweets en plus
# ou en moins

df = pd.read_excel('Labeling_TextBlob.xlsx', engine='openpyxl')
cleaned_lines = df['cleaned_text'].tolist()


sia = SentimentIntensityAnalyzer()

def detect_orientation(scores):
    """
    Détermine l'orientation dominante (positive, neutre ou négative)
    à partir des scores 'neg', 'neu' et 'pos'.

    Args:
        scores (dict): Un dictionnaire contenant les clés 'neg', 'neu', 'pos'.

    Returns:
        str: 'positive', 'negative' ou 'neutre'
    """
    dominant = max(('negative', scores['neg']),
                   ('neutre', scores['neu']),
                   ('positive', scores['pos']),
                   key=lambda x: x[1])[0]
    return dominant

def detect_orientation_with_compound(scores):
    """
    Détermine l'orientation en utilisant le score 'compound' si présent,
    sinon utilise le score dominant parmi 'neg', 'neu' et 'pos'.

    Returns:
        str: 'positive', 'negative' ou 'neutre'
    """
    if 'compound' in scores:
        c = scores['compound']
        if c >= 0.05:
            return 'positive'
        elif c <= -0.05:
            return 'negative'
        else:
            return 'neutre'
    else:
        return detect_orientation(scores)


#### Remplir la fichier csv et calcul des pourcentages

pourcentage_Neu, pourcentage_Neg, pourcentage_Pos =0,0,0


data = []
for i in range(len(cleaned_lines)):
    scores = sia.polarity_scores(cleaned_lines[i])
    decision = detect_orientation_with_compound(scores) 
    if decision == "neutre":
        pourcentage_Neu += 1
        data.append([i,0,cleaned_lines[i]])
    
    elif decision =="negative":
        pourcentage_Neg += 1
        data.append([i,-1,cleaned_lines[i]])

    else:
        pourcentage_Pos += 1 
        data.append([i,1,cleaned_lines[i]])

        

pourcentage_Neu = (pourcentage_Neu/len(cleaned_lines))*100
pourcentage_Neg = (pourcentage_Neg/len(cleaned_lines))*100
pourcentage_Pos = (pourcentage_Pos/len(cleaned_lines))*100

print("Le pourcentage des tweet neutre est : ")
print(pourcentage_Neu)

print("Le pourcentage des tweet negative est : ")
print(pourcentage_Neg)

print("Le pourcentage des tweet positive est : ")
print(pourcentage_Pos)
     
     
###Écriture dans le fichier ####

with open('Labeling_VADER.csv', mode='w', newline='', encoding='utf-8') as fichier:
    writer = csv.writer(fichier)
    writer.writerows(data)    
     

# Labels pour chaque part
labels = ['pourcentage_Neu', 'pourcentage_Neg', 'pourcentage_Pos']
values = [pourcentage_Neu, pourcentage_Neg, pourcentage_Pos]

# Création du graphique circulaire
plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)

# Rendre le graphique circulaire (sinon c’est une ellipse)
plt.axis('equal')

# Afficher le graphique
plt.title("Répartition en pourcentages")
plt.show()
    


