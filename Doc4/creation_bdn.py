import nltk
import re
import csv
import os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize, pos_tag

# Télécharger les ressources si ce n’est pas déjà fait
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('averaged_perceptron_tagger')



from nltk.corpus import wordnet

def get_wordnet_pos(treebank_tag):
    """Convertit les tags Penn Treebank en tags WordNet pour lemmatization"""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    else:
        return wordnet.NOUN  # Par défaut



seen_texts = set()
all_cleaned_texts = []
# Charger les tweets
with open('twitter_dataset.csv', "r", encoding="utf-8") as f:
#with open('twitter_dataset.csv', "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for i, row in enumerate(reader):
        if i == 10000:
            break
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


filtered_words = set()

for line in all_cleaned_texts:
    tokens = word_tokenize(line)
    tagged = pos_tag(tokens)
    for word, tag in tagged:
        if word in stop_words or len(word) <= 2 or any(c.isdigit() for c in word):
            continue
        wn_tag = get_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(word, pos=wn_tag)
        if tag in adjective_tags or tag in verb_tags:
            filtered_words.add(lemma)


filtered_words = sorted(filtered_words)

### Chargement des mots déjà annotés (si le fichier existe)
annotated_words = set()
if os.path.exists("resultats_verbes_adjectifs.csv"):
    with open("resultats_verbes_adjectifs.csv", mode="r", encoding="utf-8") as fichier:
        reader = csv.reader(fichier)
        next(reader)  # Ignorer l'en-tête
        for row in reader:
            if row:
                annotated_words.add(row[0])

### Annotation manuelle des mots
def test_input(val):
    return val in ["NEU", "POS1", "NEG1", "NEG2", "POS2", "OUT"]

mots_polarises = []

for word in filtered_words:
    if word in annotated_words:
        continue  # Ne pas redemander si déjà annoté
    while True:
        sentiment = input(f"Le mot : '{word}' est-il POS1, POS2, NEG1, NEG2, NEU ou OUT ? : ").strip().upper()
        if test_input(sentiment):
            break
        else:
            print("⚠️ Saisie invalide. Utilisez : POS1, POS2, NEG1, NEG2, NEU ou OUT.")
    mots_polarises.append([word, sentiment])

# Ajout au fichier CSV existant (ou création s’il n’existe pas)
write_header = not os.path.exists("resultats_verbes_adjectifs.csv")

with open("resultats_verbes_adjectifs.csv", mode="a", newline="", encoding="utf-8") as fichier:
    writer = csv.writer(fichier)
    if write_header:
        writer.writerow(["Mot", "Sentiment"])
    writer.writerows(mots_polarises)

print("✅ Fichier CSV mis à jour avec les nouveaux mots annotés.")
