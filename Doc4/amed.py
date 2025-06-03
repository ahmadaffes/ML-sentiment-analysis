import nltk
import re
import csv
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize, pos_tag

# Télécharger les ressources si ce n’est pas déjà fait
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')
# nltk.download('averaged_perceptron_tagger')

# Charger les tweets
with open("/content/drive/MyDrive/csv/twitter_dataset.csv", "r", encoding="utf-8") as file:
    lines = [next(file) for _ in range(100)]

# Nettoyage des tweets
def clean_tweet(text):
    text = re.sub(r"http\S+|@\S+|#\S+|RT", "", text)  # Supprimer URL, mentions, hashtags, "RT"
    text = re.sub(r"[^\w\s]", "", text)               # Supprimer la ponctuation
    return text.lower().strip()

cleaned_lines = [clean_tweet(line) for line in lines]

# Initialisation
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
adjective_tags = {"JJ", "JJR", "JJS"}
verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}

filtered_words = set()

# Traitement de chaque ligne
for line in cleaned_lines:
    tokens = word_tokenize(line)
    tagged = pos_tag(tokens)
    for word, tag in tagged:
        if word in stop_words or len(word) <= 2 or any(c.isdigit() for c in word):
            continue
        lemma = lemmatizer.lemmatize(word)
        if tag in adjective_tags or tag in verb_tags:
            filtered_words.add(lemma)

filtered_words = sorted(filtered_words)

### Annotation manuelle des mots
def test_input(val):
    return val in ["NEU", "POS1", "NEG1", "NEG2", "POS2", "OUT"]

mots_polarises = []

for word in filtered_words:
    while True:
        sentiment = input(f"Le mot : '{word}' est-il POS1, POS2, NEG1, NEG2, NEU ou OUT ? : ").strip().upper()
        if test_input(sentiment):
            break
        else:
            print("⚠️ Saisie invalide. Utilisez : POS1, POS2, NEG1, NEG2, NEU ou OUT.")
    mots_polarises.append([word, sentiment])

# Écriture dans un fichier CSV
with open('resultats_verbes_adjectifs.csv', mode='w', newline='', encoding='utf-8') as fichier:
    writer = csv.writer(fichier)
    writer.writerow(["Mot", "Sentiment"])
    writer.writerows(mots_polarises)

print("✅ Fichier CSV sauvegardé sous 'resultats_verbes_adjectifs.csv'")
