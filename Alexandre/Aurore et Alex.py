import pandas as pd
import csv
import re
from collections import defaultdict
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords
import nltk
import matplotlib.pyplot as plt

# Téléchargement des ressources nécessaires
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')

# 🔁 Charger les polarités
df_polarites = pd.read_csv("./Alexandre/mots_lemmatise_avec_sentiment.csv", sep=";")
df_polarites.columns = df_polarites.columns.str.strip().str.lower()
polarite_dict = {row["mot"]: row["sentiment"] for _, row in df_polarites.iterrows()}

# 🔧 Initialisations
inverted_index = defaultdict(set)
stopwords_en = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
seen_texts = set()
tweet_data = []
word_pos_set = set()

adjective_tags = {"JJ", "JJR", "JJS"}
verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}

negations = {"no", "not", "n't", "never", "none", "nobody", "nothing", "nowhere", "neither", "cannot"}

def verif_neg(tweet):
    tokens = tweet.split(' ')
    negation_count = sum(1 for mot in tokens if mot in negations or "n't" in mot)
    return negation_count % 2 != 0  # impair = vrai = négatif

# 🧪 Lecture et analyse des tweets
with open('RihannaConcert2016En.txt', "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for row in reader:
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

        # Nettoyage texte
        cleaned_text = tweet_text.lower()
        cleaned_text = re.sub(r"http\S+|@\S+|#\S+", "", cleaned_text)
        cleaned_text = re.sub(r"\d+", "", cleaned_text)
        cleaned_text = re.sub(r"\[\[.*?\]\]", "", cleaned_text)
        cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

        if cleaned_text in seen_texts:
            continue
        seen_texts.add(cleaned_text)

        # Séparation en propositions
        propositions = re.split(r'[.,;:!?…_\-]+|\b(?:and|or|but|so|because|although|however|though|yet|while|whereas)\b', cleaned_text)

        sc_prop = []
        longpol = 0

        for prop in propositions:
            if not prop.strip():
                continue
            polarities = []
            valeur_neg = -1 if verif_neg(prop) else 1

            # Tokenisation et POS tagging
            words = word_tokenize(prop)
            pos_tags = pos_tag(words)

            for word, tag in pos_tags:
                lemma = lemmatizer.lemmatize(word.lower())
                if lemma in stopwords_en:
                    continue
                if tag in adjective_tags or tag in verb_tags:
                    word_pos_set.add((lemma, tag))
                    sentiment = polarite_dict.get(lemma)

                    if sentiment == "POS1":
                        polarities.append(0.5 * valeur_neg)
                    elif sentiment == "POS2":
                        polarities.append(1.0 * valeur_neg)
                    elif sentiment == "NEG1":
                        polarities.append(-0.5 * valeur_neg)
                    elif sentiment == "NEG2":
                        polarities.append(-1.0 * valeur_neg)
                    elif sentiment == "NEU":
                        polarities.append(0)

            if polarities:
                sc_prop.append(sum(polarities))
                longpol += len(polarities)

        # Définir le sentiment global
        if sc_prop:
            score = sum(sc_prop) / longpol
            if score > 0.2:
                global_sentiment = "POS"
            elif score < -0.2:
                global_sentiment = "NEG"
            else:
                global_sentiment = "NEU"
        else:
            global_sentiment = "NEU"
            score = 0

        tweet_data.append((tweet_id, tweet_text, cleaned_text, global_sentiment, round(score, 3)))

# 🔢 Résultats
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])
df_word_pos = pd.DataFrame(list(word_pos_set), columns=["Mot", "Nature"])

# 📊 Affichage histogramme
plt.figure(figsize=(10, 6))
plt.hist(df_sentiments["Score"], bins=20, color="skyblue", edgecolor="black")
plt.title("Répartition des scores de sentiment des tweets")
plt.xlabel("Score moyen du tweet")
plt.ylabel("Nombre de tweets")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("histogramme_sentiments.png")
plt.show()
