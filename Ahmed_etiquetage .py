import nltk
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
from nltk.sentiment import SentimentIntensityAnalyzer

# Télécharger les ressources nécessaires
"""
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
"""

# Lire le fichier Excel
df = pd.read_excel('Labeling_Axel.xlsx', engine='openpyxl')

# Extraire la colonne "x$" et la convertir en liste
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
pourcentage_Neu =0
pourcentage_Neg =0
pourcentage_Pos =0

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

       
  
    
"""  
print("Le pourcentage des tweet neutre est : ")
print((pourcentage_Neu/len(lines))*100)

print("Le pourcentage des tweet negative est : ")
print((pourcentage_Neg/len(lines))*100)

print("Le pourcentage des tweet positive est : ")
print((pourcentage_Pos/len(lines))*100)
     """
     
###Écriture dans le fichier ####
import csv 

with open('Labelling_Ahmed.csv', mode='w', newline='', encoding='utf-8') as fichier:
    writer = csv.writer(fichier)
    writer.writerows(data)    
     
     
        

# Tokenisation, suppression des stopwords et lemmatisation
"""stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def process_line(line):
    tokens = nltk.word_tokenize(line)
    return [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]


tokenized = [process_line(line) for line in cleaned_lines]

"""

