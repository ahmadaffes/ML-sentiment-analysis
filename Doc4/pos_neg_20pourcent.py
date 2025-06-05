import pandas as pd
import csv
import re
from collections import defaultdict, Counter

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
#df_polarites = pd.read_csv("/content/drive/MyDrive/csv/mots_sentiments_20p.csv", sep=";")
df_polarites = pd.read_csv("./Doc4/mots_sentiments_20p.csv", sep=";")
print(df_polarites.columns)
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
#with open('/content/drive/MyDrive/csv/twitter_dataset.csv', "r", encoding="utf-8") as f:
with open('./Doc4/twitter_dataset.csv', "r", encoding="utf-8") as f:
    df_tweets = pd.read_csv(f, quotechar='"', encoding="utf-8")
    for i, row in df_tweets.iterrows():
        tweet_id = int(row["Tweet_ID"])  # ou "TweetID", adapte selon les noms de colonnes
        tweet_text = str(row["Text"])  # adapte ce nom aussi
        original_text = re.sub(r"\s+", " ", tweet_text).strip()

        # Nettoyage
        # Nettoyage basique du texte : suppression des URLs, hashtags, mentions
        tweet_text = re.sub(r"http\S+|@\S+|#\S+", "", tweet_text).strip('"')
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
            global_sentiment = "POS"
          elif score < -0.2:
            global_sentiment = "NEG"
            #print(tweet_text)
          else:
            global_sentiment = "NEU"
        else:
          global_sentiment = "NEU"  # Aucun mot trouvé
        '''print(sc_prop)
        print(score)
        print(global_sentiment)
        print(tweet_text)
        print('________________')'''

        tweet_data.append((tweet_id, original_text, cleaned_text, global_sentiment, round(score, 3) if sc_prop else 0))


# DataFrame résultats
df_sentiments = pd.DataFrame(tweet_data, columns=["ID", "Original", "Cleaned", "Sentiment", "Score"])

import os

# Chemin du fichier résultat
#csv_path = "/content/drive/MyDrive/csv/resultats_tweets_sentiments_20p.csv"
csv_path = "./Doc4/resultats_tweets_sentiments_20p.csv"

# Créer ou mettre à jour le fichier
if os.path.exists(csv_path):
    # Charger l'existant
    df_existing = pd.read_csv(csv_path, sep=";")

    # Fusionner avec les nouveaux résultats sur la colonne 'ID'
    df_final = pd.concat([df_existing, df_sentiments])

    # Supprimer les doublons d'ID, en gardant le plus récent (le dernier rencontré)
    df_final.drop_duplicates(subset="ID", keep="last", inplace=True)
else:
    # Le fichier n'existe pas encore, donc on crée à partir de zéro
    df_final = df_sentiments

# Sauvegarde finale
try:
    df_final.to_csv(csv_path, index=False, sep=";")
    print(f"✅ Données sauvegardées dans {csv_path}")
except PermissionError:
    # Fichier verrouillé ou déjà ouvert
    print(f"❌ Impossible de sauvegarder {csv_path} (fichier ouvert ou protégé)")
    # Sauvegarde de secours
    #backup_path = "/content/drive/MyDrive/csv/resultats_tweets_sentiments_backup_20p.csv"
    backup_path = "resultats_tweets_sentiments_backup_20p.csv"
    df_final.to_csv(backup_path, index=False, sep=";")
    print(f"✅ Données sauvegardées dans {backup_path} à la place.")

import matplotlib.pyplot as plt
import seaborn as sns

# Compter le nombre de tweets par type de sentiment
sentiment_counts = df_sentiments["Sentiment"].value_counts().sort_index()
labels_map = {"NEG": "Négatif", "NEU": "Neutre", "POS": "Positif"}
labels = [labels_map[val] for val in sentiment_counts.index]

# Affichage en barres 
plt.figure(figsize=(8, 5))
sns.barplot(x=labels, y=sentiment_counts.values, palette="pastel")
plt.title("Répartition des sentiments des " + str(len(df_sentiments))+" tweets")
plt.xlabel("Sentiment")
plt.ylabel("Nombre de tweets")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
#plt.savefig("barplot_sentiments_labels.png")
plt.show()
