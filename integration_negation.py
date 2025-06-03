import pandas as pd
import csv
import re
from collections import defaultdict, Counter

from textblob import download_corpora
from textblob import TextBlob

import nltk
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize

nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('stopwords')

# Charger les mots avec polarité
#df_polarites = pd.read_csv("/content/drive/MyDrive/csv/mots_polarises-3.csv", sep=";")
df_polarites = pd.read_csv("mots_polarises-3.csv", sep=";")
polarite_dict = {
    row["Mot"]: row["Sentiment"] for _, row in df_polarites.iterrows()
}

# Initialiser les ressources
inverted_index = defaultdict(set)
stopwords_en = set(stopwords.words('english'))
seen_texts = set()
tweet_data = []
word_pos_set = set()

# Tags utiles
adjective_tags = {"JJ", "JJR", "JJS"}
verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}

#fonction de verification des négations
negations = {
    "no", "not", "n't", "never", "none", "nobody", "nothing", "nowhere", "neither", "cannot", "can't", "don't", "doesn't", "won't", "isn't", "wasn't", "didn't", "hadn't", "shouldn't"
}

def verif_neg(tweet):
    tokens = tweet.split(' ')
    negation_count = 0
    for mot in tokens:
      if mot in negations or "n't" in mot:
        negation_count += 1
    if negation_count%2 == 0:      #si un nombre paire de négation -> double négations
      return 0
    return 1

# Analyse des tweets
#with open('/content/drive/MyDrive/csv/RihannaConcert2016En.txt', "r", encoding="utf-8") as f:
with open('RihannaConcert2016En.txt', "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for row in reader:
        polarities = []         #on y rentrera les differents indicateurs positif +1 ou negatifs -1 du tweet
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

        # Nettoyage
        # Nettoyage basique du texte : suppression des URLs, hashtags, mentions
        tweet_text = re.sub(r"http\S+|@\S+|#\S+", "", tweet_text)
        # Supprimer les chiffres
        tweet_text = re.sub(r"\d+", "", tweet_text)
        # Passer en minuscules
        tweet_text = tweet_text.lower()
        # Nettoyer les espaces multiples
        tweet_text = re.sub(r"\s+", " ", tweet_text).strip()
        # Enlever les videos
        tweet_text = re.sub(r"\[\[.*?\]\]", "", tweet_text)
        
        # separation en proposition et analyse négation
        propositions = re.split(r'[.,;:!?…_-]+', tweet_text)
        for prop in propositions:
          if verif_neg(prop)==1:
            polarities.append(-1)
            
        cleaned_text = re.sub(r"[^\w\s]", "", tweet_text.lower()) #pour la ponctuation

        if cleaned_text in seen_texts:
            continue
        seen_texts.add(cleaned_text)

        # POS tagging
        words = word_tokenize(cleaned_text)
        tagged = pos_tag(words)

        for word, tag in tagged:
            if word not in stopwords_en and (tag in adjective_tags or tag in verb_tags):
                word_pos_set.add((word, tag))
                sentiment = polarite_dict.get(word)

                if sentiment == "POS":
                    polarities.append(1)
                elif sentiment == "NEG":
                    polarities.append(-1)
                elif sentiment == "NEU":
                    polarities.append(0)
                # OUT est ignoré notament mot deja traité avec negation

        if polarities:
            score = sum(polarities) / len(polarities)
            if score > 0.2:
                global_sentiment = "POS"
            elif score < -0.2:
                global_sentiment = "NEG"
            else:
                global_sentiment = "NEU"
        else:
            global_sentiment = "NEU"  # Aucun mot trouvé

        tweet_data.append((tweet_id, tweet_text, cleaned_text, global_sentiment, round(score, 3) if polarities else 0))


# DataFrame résultats
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])
df_word_pos = pd.DataFrame(list(word_pos_set), columns=["Mot", "Nature"])

import matplotlib.pyplot as plt

# Créer le DataFrame avec les scores
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])

# Affichage de l'histogramme
plt.figure(figsize=(10, 6))
plt.hist(df_sentiments["Score"], bins=20, color="skyblue", edgecolor="black")
plt.title("Répartition des scores de sentiment des tweets")
plt.xlabel("Score moyen du tweet")
plt.ylabel("Nombre de tweets")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("histogramme_sentiments.png")
plt.show()
