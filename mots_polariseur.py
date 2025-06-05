
### Ce code était utilisé pour semi-automatiser la méthode manuelle
### EN fait, il prend la base de donnée et avec une fontion input()
### On enregistre si le mot est POS2, POS1, NEU, NEG1 ou NEG2
##A la fin, il renvoie un fichier csv


import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter
from nltk.sentiment import SentimentIntensityAnalyzer

# Télécharger les ressources nécessaires
"""nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')"""

# Lire le fichier texte
with open("CorpusEventTwitter/RihannaConcert2016En.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()

# Nettoyer les tweets
def clean_tweet(text):
    text = re.sub(r"http\S+", "", text)  # Supprimer les URLs
    text = re.sub(r"RT", "", text)       # Supprimer "RT"
    text = re.sub(r"@\w+", "", text)     # Supprimer les mentions
    text = re.sub(r"#\w+", "", text)     # Supprimer les hashtags
    text = re.sub(r"[^\w\s]", "", text)  # Supprimer la ponctuation
    return text.lower().strip()

cleaned_lines = [clean_tweet(line) for line in lines]


stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def process_line(line):
    tokens = nltk.word_tokenize(line)
    return [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]

tokenized = [process_line(line) for line in cleaned_lines]

all_words = [word for tokens in tokenized for word in tokens]


all_words = list(set(all_words))

all_words = [mot for mot in all_words if not any(c.isdigit() for c in mot)]


##### Input ####
mots_polarise = []

def test_input(str):
    mots_corrects = ["NEU","POS1","NEG1","NEG2","POS2","OUT"]
    if str not in mots_corrects:
        return False
    else:
        return True

for i in all_words:
    while True:
        m = input("le mot : {} est il positive, negative ou neutre : ".format(i))
        test_bool = test_input(m)
        if test_bool == True:
            break
        else:
            print("faut taper neu, pos ou neg")
    mots_polarise.append([i,m])

#### Fin Input###

    
###Écriture dans le fichier ####
import csv 

with open('resultats.csv', mode='w', newline='', encoding='utf-8') as fichier:
    writer = csv.writer(fichier)
    writer.writerows(mots_polarise)    

