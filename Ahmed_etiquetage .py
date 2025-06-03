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


for i in range(len(lines)):
    scores = sia.polarity_scores(cleaned_lines[i])
    decision = detect_orientation_with_compound(scores) 
    if decision == "neutre":
        pourcentage_Neu += 1
    elif decision =="negative":
        pourcentage_Neg += 1
    else:
       pourcentage_Pos += 1 
    
print("Le pourcentage des tweet neutre est : ")
print((pourcentage_Neu/len(lines))*100)

print("Le pourcentage des tweet negative est : ")
print((pourcentage_Neg/len(lines))*100)

print("Le pourcentage des tweet positive est : ")
print((pourcentage_Pos/len(lines))*100)
        

# Tokenisation, suppression des stopwords et lemmatisation
"""stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def process_line(line):
    tokens = nltk.word_tokenize(line)
    return [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]


tokenized = [process_line(line) for line in cleaned_lines]

"""

