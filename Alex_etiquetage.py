import pandas as pd
import csv
import re
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
from textblob import download_corpora
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk import pos_tag, word_tokenize
from nltk.stem import WordNetLemmatizer
"""
nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('stopwords')
nltk.download('wordnet')
"""
lemmatizer = WordNetLemmatizer()


# Charger les mots avec polarité
#df_polarites = pd.read_csv("/content/drive/MyDrive/csv/mots_lemmatise_avec_sentiment.csv", sep=";")
df_polarites = pd.read_csv("mots_lemmatise_avec_sentiment.csv", sep=";")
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



df = pd.read_excel('Labeling_Axel.xlsx', engine='openpyxl')

cleaned_lines = df['cleaned_text'].tolist()


for cleaned_text in cleaned_lines:
  
  propositions = re.split(r'[.,;:!?…_\-]+|\b(?:and|or|but|so|because|although|however|though|yet|while|whereas|with|what|who|when|where)\b', cleaned_text)
  sc_prop =[]
  longpol =0
  for prop in propositions:
    polarities = []         #on y rentrera les differents indicateurs positif +1 ou negatifs -1 du tweet
    if verif_neg(prop)==1:
      valeur_neg =-1
    else:
      valeur_neg = 1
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
  tweet_data.append([cleaned_text, global_sentiment])




df = pd.DataFrame(tweet_data)

df.to_excel("Label_Alex.xlsx", index=False, header=False)


# DataFrame résultats
#df_sentiments = pd.DataFrame(tweet_data, columns=["Cleaned", "Sentiment", "Score"])


"""# Affichage de l'histogramme
plt.figure(figsize=(10, 6))
plt.hist(df_sentiments["Score"], bins=20, color="skyblue", edgecolor="black")
plt.title("Répartition des scores de sentiment des tweets")
plt.xlabel("Score moyen du tweet")
plt.ylabel("Nombre de tweets")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("histogramme_sentiments.png")
plt.show()"""
