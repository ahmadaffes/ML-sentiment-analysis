####AFFICHAGE CORRECT
import pandas as pd
import csv
import re
import seaborn as sns
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

from textblob import download_corpora
from textblob import TextBlob

import nltk
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('stopwords')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()


# Charger les mots avec polarité
df_polarites = pd.read_csv("./Rihanna/Lemmes_avec_Sentiments.csv", sep=",")
#df_polarites = pd.read_csv("mots_polarises-3.csv", sep=";")
polarite_dict = {
    row["Mot"]: row["Sentiment"] for _, row in df_polarites.iterrows()
}

# Initialiser les ressources
inverted_index = defaultdict(set)
stopwords_en = set(stopwords.words('english'))
seen_texts = set()
tweet_data = []
word_pos_set = set()

'''# Tags utiles
adjective_tags = {"JJ", "JJR", "JJS"}
verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}'''

#fonction de verification des négations
negations = {
    "no", "not", "n't", "never", "none", "nobody", "nothing", "nowhere", "neither", "cannot"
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
with open('./Rihanna/RihannaConcert2016En_neg.txt', "r", encoding="utf-8") as f:
#with open('RihannaConcert2016En.txt', "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Ignorer l’en-tête
    for row in reader:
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
        cleaned_text = re.sub(r"\[\[.*?\]\]", "", tweet_text)
        
        if cleaned_text in seen_texts:
            continue
        seen_texts.add(cleaned_text)

        # separation en proposition et analyse négation
        #propositions = re.split(r'[.,;:!?…_-]+', tweet_text)
        propositions = re.split(r'[.,;:!?…_\-]+|\b(?:and|or|but|so|because|although|however|though|yet|while|whereas|with|what|who|when|where)\b', cleaned_text)
        sc_prop =[]
        longpol =0
        'print(tweet_text)'
        for prop in propositions:
          polarities = []         #on y rentrera les differents indicateurs positif +1 ou negatifs -1 du tweet
          if verif_neg(prop)==1:
            valeur_neg =-1
          else:
            valeur_neg = 1
          #cleaned_text = re.sub(r"[^\w\s]", "", prop.lower()) #pour la ponctuation
          'print(prop)'
          # POS tagging
          words = word_tokenize(prop)
          for word in words:
            lemma = lemmatizer.lemmatize(word)
            if lemma not in stopwords_en:
                word_pos_set.add(lemma)
                sentiment = polarite_dict.get(lemma)

                if sentiment == "POS1":
                    polarities.append(0.5*valeur_neg)
                elif sentiment == "POS2":
                    polarities.append(1*valeur_neg)
                elif sentiment == "NEG1":
                    polarities.append(-0.5*valeur_neg)
                elif sentiment == "NEG2":
                    polarities.append(-1*valeur_neg)
                elif sentiment == "NEU":
                    polarities.append(0)
                # OUT est ignoré notament mot deja traité avec negation
                '''print(polarities)
                print(lemma)'''
          if polarities:
            sc_prop.append(sum(polarities))
            longpol += len(polarities)
          elif valeur_neg==-1:
            sc_prop.append(valeur_neg*0.5)
            longpol += 1
        if sc_prop:    
          score = sum(sc_prop)
          if score > 0.2:
            global_sentiment = 1
          elif score < -0.2:
            global_sentiment = -1
            #print(tweet_text)
          else:
            global_sentiment = 0
        else:
          global_sentiment = 0  # Aucun mot trouvé
        '''print(sc_prop)
        print(score)
        print(global_sentiment)
        print(tweet_text)
        print('________________')'''

        tweet_data.append((tweet_id, tweet_text, cleaned_text, global_sentiment, round(score, 3) if sc_prop else 0))


# Créer le DataFrame avec les scores
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])
#Enregistrer les résultats
df_sentiments.to_csv("./Rihanna/resultats.csv", index=False, sep=";")
# Compter le nombre de tweets par type de sentiment
sentiment_counts = df_sentiments["Sentiment"].value_counts().sort_index()
labels_map = {-1: "Négatif", 0: "Neutre", 1: "Positif"}
labels = [labels_map[val] for val in sentiment_counts.index]

# Affichage en barres 
plt.figure(figsize=(8, 5))
sns.barplot(x=labels, y=sentiment_counts.values, palette="pastel")
plt.title("Répartition des sentiments des " + str(len(df_sentiments))+" tweets")
plt.xlabel("Sentiment")
plt.ylabel("Nombre de tweets")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("barplot_sentiments_labels.png")
plt.show()
