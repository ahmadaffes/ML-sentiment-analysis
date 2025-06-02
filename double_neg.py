#DOUBLE NEGATION

import csv
import re
from collections import defaultdict

import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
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

# Charger les tweets
with open('/content/drive/MyDrive/csv/RihannaConcert2016En.txt', "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l'en-tête
    tot_neg=0
    for row in reader:
        tweet_id = int(row[0].strip('"'))
        tweet_text = row[1].strip('"')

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

        # separation en proposition 
        propositions = re.split(r'[.,;:!?…_-]+', tweet_text)
        neg =0
        pos =0
        for prop in propositions:
          if verif_neg(prop)==1:
            neg +=1
          else:
            pos+=1
        if neg>0:
          tot_neg+=1
          print('Negatif')
          print(tweet_text)
    print(tot_neg)
        #else:
          #print(tweet_text)
          

