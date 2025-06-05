### DESCRIPTION :
### Ce code prend la base de donnée Rihanna (ligne 25 ) après il fait la lematization 
### et tout et rend à la fin du graph et un fichier csv
### Il utilise les méthodes VADER et TextBlob

import pandas as pd
from textblob import TextBlob
import re
from nltk.stem import WordNetLemmatizer
from collections import defaultdict
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
import matplotlib.pyplot as plt

#nltk.download('vader_lexicon')
#nltk.download('punkt')
#nltk.download('wordnet')
#nltk.download('omw-1.4')
#nltk.download('stopwords')
stopwords_en = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
analyzer = SentimentIntensityAnalyzer()


# Charger le fichier
df = pd.read_csv('CorpusEventTwitter/RihannaConcert2016En.txt')

# Nettoyage des textes
def clean_text(text):

    text = re.sub(r"http\S+|@\S+|#\S+", "", text)  
    text = re.sub(r"[^\w\s]", "", text)  
    text = text.lower()  
    text = re.sub(r"\d+", "", text)
    words = text.split()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(lemmatized_words)
def creer_data(df):
    df['cleaned_text'] = df.iloc[:, 1].astype(str).apply(clean_text)

# Supprimer les doublons basés sur le texte nettoyé
    df = df.drop_duplicates(subset='cleaned_text').reset_index(drop=True)

# Créer l’index inversé
    inverted_index = defaultdict(set)

    for idx, row in df.iterrows():
        tweet_id = row[0]  # colonne ID
        words = row['cleaned_text'].split()
        for word in words:
            if word not in stopwords_en:
                inverted_index[word].add(tweet_id)

# Construire DataFrame de l’index inversé
    index_inverse = pd.DataFrame(
        [(word, sorted(tweet_ids)) for word, tweet_ids in inverted_index.items()],
        columns=["Mot", "Liste_IDs"]
    )
    index_inverse["Freq"] = index_inverse["Liste_IDs"].apply(len)
    index_inverse = index_inverse.sort_values(by="Freq", ascending=False).reset_index(drop=True)

# Ajouter la polarité de sentiment
    df['sentiment_polarity'] = df['cleaned_text'].apply(lambda x: TextBlob(x).sentiment.polarity)
    return index_inverse, df

index_inverse, df = creer_data(df)

# Afficher les résultats
#print(df.head())
#print(index_inverse.head())

import matplotlib.pyplot as plt

df['vader_score'] = df['cleaned_text'].apply(lambda x: analyzer.polarity_scores(x)['compound'])

# --- Plot des histogrammes normalisés ---
import matplotlib.pyplot as plt

# Supposons que tu veux classer les sentiments en : négatif, neutre, positif
def get_sentiment_counts(scores):
    negative = sum(score < -0.05 for score in scores)
    neutral = sum(-0.05 <= score <= 0.05 for score in scores)
    positive = sum(score > 0.05 for score in scores)
    return [negative, neutral, positive]

# Calcul des proportions
textblob_counts = get_sentiment_counts(df['sentiment_polarity'])
vader_counts = get_sentiment_counts(df['vader_score'])

labels = ['Négatif', 'Neutre', 'Positif']
colors = ['lightcoral', 'gold', 'lightgreen']

# Création des camemberts
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# TextBlob
axes[0].pie(
    textblob_counts,
    labels=labels,
    autopct='%1.1f%%',
    colors=colors,
    startangle=90
)
axes[0].set_title('Répartition des sentiments (TextBlob)')
axes[0].axis('equal')  # Cercle parfait

# VADER
axes[1].pie(
    vader_counts,
    labels=labels,
    autopct='%1.1f%%',
    colors=colors,
    startangle=90
)
axes[1].set_title('Répartition des sentiments (VADER)')
axes[1].axis('equal')

plt.tight_layout()
plt.show()




pd.set_option('display.max_colwidth', None)
tweets_positifs = df[(df['vader_score'] >= 0.03) & (df['sentiment_polarity'] >= 0.03)]
tweets_negatifs = df[(df['vader_score'] <= -0.03) & (df['sentiment_polarity'] <= -0.03)]


tweets_neutres = df.drop(
    tweets_positifs.index.union(tweets_negatifs.index)
)


df['label'] = None

# Positifs => 1
df.loc[tweets_positifs.index, 'label'] = 1

# Négatifs => -1
df.loc[tweets_negatifs.index, 'label'] = -1

# Neutres => 0
df.loc[tweets_neutres.index, 'label'] = 0

df.to_excel("Labeling_TextBlob.xlsx", index=False)
#df.to_csv("Labeling_Axel.csv", index=False)