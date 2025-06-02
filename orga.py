import pandas as pd

import csv
import re
from collections import defaultdict

# Initialiser l'index inversé
inverted_index = defaultdict(set)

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

        # Tokenisation
        words = tweet_text.split()

        # Remplir l'index inversé
        for word in words:
            inverted_index[word].add(tweet_id)

# Conversion en liste pour affichage/traitement
for word in sorted(inverted_index.keys()):
    print(f"{word}: {sorted(inverted_index[word])}")
