import pandas as pd

import csv
import re
from collections import defaultdict

import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Initialiser l'index inversé
inverted_index = defaultdict(set)
stopwords_en = set(stopwords.words('english'))

# Charger les tweets
with open("RihannaConcert2016En.txt", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l'en-tête
    for row in reader:
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

        # Nettoyage basique du texte : suppression des URLs, hashtags, mentions, ponctuation
        tweet_text = re.sub(r"http\S+|@\S+|#\S+", "", tweet_text)
        tweet_text = re.sub(r"[^\w\s]", "", tweet_text)
        tweet_text = tweet_text.lower()
        tweet_text = re.sub(r"\d+", "", tweet_text)

        # Tokenisation
        words = tweet_text.split()
        for word in words:
            if word not in stopwords_en:
                inverted_index[word].add(tweet_id)

# Conversion en liste pour affichage/traitement
#for word in sorted(inverted_index.keys()):
#    print(f"{word}: {sorted(inverted_index[word])}")

df = pd.DataFrame(
    [(word, sorted(tweet_ids)) for word, tweet_ids in inverted_index.items()],
    columns=["Mot", "Liste_IDs"]
).sort_values(by="Mot")
df["Freq"] = df["Liste_IDs"].apply(len)
df = df.sort_values(by="Freq", ascending=False).reset_index(drop=True)
print(df)
