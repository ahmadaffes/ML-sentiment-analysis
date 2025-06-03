import pandas as pd
import csv
import re
from collections import defaultdict, Counter

from textblob import download_corpora
from textblob import TextBlob

import nltk
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')

# Charger les mots avec polarité
df_polarites = pd.read_csv("./Alexandre/mots_polarises.csv", sep=";")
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

# Analyse des tweets
with open("RihannaConcert2016En.txt", "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for row in reader:
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

        # Nettoyage
        cleaned_text = re.sub(r"http\S+|@\S+|#\S+", "", tweet_text)
        cleaned_text = re.sub(r"[^\w\s]", "", cleaned_text.lower())
        cleaned_text = re.sub(r"\d+", "", cleaned_text)

        if cleaned_text in seen_texts:
            continue
        seen_texts.add(cleaned_text)

        # POS tagging
        words = word_tokenize(cleaned_text)
        tagged = pos_tag(words)

        polarities = []
        for word, tag in tagged:
            if word not in stopwords_en and (tag in adjective_tags or tag in verb_tags):
                word_pos_set.add((word, tag))
                sentiment = polarite_dict.get(word)

                if sentiment == "POS2":
                    polarities.append(1)
                if sentiment == "POS1":
                    polarities.append(0.5)
                elif sentiment == "NEG2":
                    polarities.append(-1)
                elif sentiment == "NEG1":
                    polarities.append(-0.5)
                elif sentiment == "NEU":
                    polarities.append(0)
                # OUT est ignoré

        if polarities:
            score = sum(polarities) / len(polarities)
            if score > 0.3:
                global_sentiment = "POS"
            elif score < -0.3:
                global_sentiment = "NEG"
            else:
                global_sentiment = "NEU"
        else:
            global_sentiment = "NEU"  # Aucun mot trouvé

        tweet_data.append((tweet_id, tweet_text, cleaned_text, global_sentiment, round(score, 3) if polarities else 0))


# DataFrame résultats
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])
df_word_pos = pd.DataFrame(list(word_pos_set), columns=["Mot", "Nature"])

#df_sentiments.to_csv("./Alexandre/tweets_classes.csv", index=False, sep=";", encoding="utf-8")
#df_word_pos.to_csv("adjectifs_et_verbes.csv", index=False, sep=";", encoding="utf-8")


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
#plt.savefig("histogramme_sentiments.png")
plt.show()


# Affichage de la répartition des sentiments (POS, NEU, NEG)
plt.figure(figsize=(6, 4))
sentiment_counts = df_sentiments["Sentiment"].value_counts().reindex(["POS", "NEU", "NEG"], fill_value=0)
sentiment_counts.plot(kind="bar", color=["green", "gray", "red"])
plt.title("Répartition des sentiments des tweets")
plt.xlabel("Sentiment")
plt.ylabel("Nombre de tweets")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
# plt.savefig("barplot_sentiments.png")
plt.show()