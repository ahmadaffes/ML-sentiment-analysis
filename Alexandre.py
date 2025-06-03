import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter

# Télécharger les ressources nécessaires
"""nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')"""

# Lire le fichier texte
with open("RihannaConcert2016En.txt", "r", encoding="utf-8") as file:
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

# Tokenisation, suppression des stopwords et lemmatisation
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def process_line(line):
    tokens = nltk.word_tokenize(line)
    return [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]

tokenized = [process_line(line) for line in cleaned_lines]

# Regrouper tous les mots en une seule liste
all_words = [word for tokens in tokenized for word in tokens]

# Compter les mots les plus fréquents
word_freq = Counter(all_words)

# Afficher les 20 mots les plus fréquents
print("20 mots les plus fréquents :")
for word, freq in word_freq.most_common(20):
    print(f"{word}: {freq}")
