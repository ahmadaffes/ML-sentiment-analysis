import nltk
import re
import csv
import os
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize, pos_tag

# nltk.download("punkt")
# nltk.download("stopwords")
# nltk.download("wordnet")
# nltk.download("averaged_perceptron_tagger")

seen_texts = set()
all_cleaned_texts = []

# Charger les tweets
with open('twitter_dataset.csv', "r", encoding="utf-8") as f:
#with open('twitter_dataset.csv', "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for i, row in enumerate(reader):
        tweet_id = int(row[0])
        tweet_text = row[2].strip('"')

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
        cleaned_text = re.sub(r"\[\[.*?\]\]", "", tweet_text)
        cleaned_text = re.sub(r"[^\w\s]", "", cleaned_text)
        if cleaned_text in seen_texts:
            continue
        seen_texts.add(cleaned_text)
        all_cleaned_texts.append(cleaned_text)


# Initialisation
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
adjective_tags = {"JJ", "JJR", "JJS"}
verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}

word_freq = Counter()

# Analyse et comptage
for line in all_cleaned_texts:
    tokens = word_tokenize(line)
    tagged = pos_tag(tokens)
    for word, tag in tagged:
        if word in stop_words or len(word) <= 2 or any(c.isdigit() for c in word):
            continue
        if tag in adjective_tags or tag in verb_tags:
            lemma = lemmatizer.lemmatize(word)
            word_freq[lemma] += 1

# Ne garder que les 10 % les plus fréquents
top_20_percent_count = max(1, int(len(word_freq) * 0.20))
most_common_words = [word for word, _ in word_freq.most_common(top_20_percent_count)]

# Chargement des mots déjà annotés
annotated_words = set()
if os.path.exists("res4.csv"):
    with open("res4.csv", mode="r", encoding="utf-8") as fichier:
        reader = csv.reader(fichier)
        next(reader, None)
        for row in reader:
            if row:
                annotated_words.add(row[0])

# Annotation manuelle
def test_input(val):
    return val in ["NEU", "POS1", "NEG1", "NEG2", "POS2", "OUT"]

mots_polarises = []
t = True

for i in range(len(most_common_words)):
    word = most_common_words[i]
    if word in annotated_words:
        continue
    while t:
        sentiment = input(f"Le mot : '{word}' est-il POS1, POS2, NEG1, NEG2, NEU ou OUT ? : ").strip().upper()
        print(sentiment)
        if test_input(sentiment):
          break
        elif sentiment =="QUIT":
          t=False
          break
        else:
            print("⚠️ Saisie invalide. Utilisez : POS1, POS2, NEG1, NEG2, NEU ou OUT.")
    if t:
      mots_polarises.append([word, sentiment])
      print("Enregistrement numéro "+str(i)+" : "+ str(mots_polarises)
      )
    if i == (len(most_common_words)-1):
      print("C'est fini !")

# Enregistrement
write_header = not os.path.exists("res4.csv")

with open("res4.csv", mode="a", newline="", encoding="utf-8") as fichier:
    writer = csv.writer(fichier)
    if write_header:

        writer.writerow(["Mot", "Sentiment"])
    writer.writerows(mots_polarises)

print("✅ Fichier CSV mis à jour avec les 20 % mots les plus fréquents annotés.")
