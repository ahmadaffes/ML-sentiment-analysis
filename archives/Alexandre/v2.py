import pandas as pd
import csv
import re
from collections import defaultdict

from textblob import download_corpora
from textblob import TextBlob

import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Initialiser l'index inversé
inverted_index = defaultdict(set)
stopwords_en = set(stopwords.words('english'))

# Ensemble pour stocker les textes déjà vus
seen_texts = set()
tweet_data = []

# Charger les tweets
with open("./Rihanna/RihannaConcert2016En.txt", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l'en-tête
    for row in reader:
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

        # Nettoyage basique du texte : suppression des URLs, hashtags, mentions, ponctuation
        cleaned_text = re.sub(r"http\S+|@\S+|#\S+", "", tweet_text)
        cleaned_text = re.sub(r"[^\w\s]", "", cleaned_text)
        cleaned_text = cleaned_text.lower()
        cleaned_text = re.sub(r"\d+", "", cleaned_text)

        # Vérifie si ce tweet (nettoyé) a déjà été traité
        if cleaned_text in seen_texts:
            continue  # on saute ce doublon
        seen_texts.add(cleaned_text)

        # Tokenisation
        words = cleaned_text.split()
        for word in words:
            if word not in stopwords_en:
                inverted_index[word].add(tweet_id)
                
                # Analyse de sentiment
        blob = TextBlob(cleaned_text)
        polarity = blob.sentiment.polarity

        if polarity > 0.1:
            sentiment = "positive"
        elif polarity < -0.1:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Stocker les infos utiles
        tweet_data.append((tweet_id, tweet_text, cleaned_text, sentiment))

# Créer un DataFrame avec les sentiments
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment"])
#Enregistrer le DataFrame des sentiments
df_sentiments.to_csv("./archives/Alexandre/RihannaConcert2016Sentiments_Clean.csv", index=False, sep=";")

# Créer le DataFrame
df = pd.DataFrame(
    [(word, sorted(tweet_ids)) for word, tweet_ids in inverted_index.items()],
    columns=["Mot", "Liste_IDs"]
).sort_values(by="Mot")

df["Freq"] = df["Liste_IDs"].apply(len)
df = df.sort_values(by="Freq", ascending=False).reset_index(drop=True)

print(df)