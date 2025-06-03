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
df = pd.read_csv('RihannaConcert2016En.txt')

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

df.to_excel("database.xlsx", index=False)

# Afficher les résultats
print(df.head())
print(index_inverse.head())

import matplotlib.pyplot as plt

# Calculer les labels VADER
def label_from_score(score):
    if score > 0.05:
        return 'positive'
    elif score < -0.05:
        return 'negative'
    else:
        return 'neutral'

df['vader_score'] = df['cleaned_text'].apply(lambda x: analyzer.polarity_scores(x)['compound'])
df['vader_label'] = df['vader_score'].apply(label_from_score)

# --- Plot des histogrammes normalisés ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# TextBlob
axes[0].hist(
    df['sentiment_polarity'],
    bins=10,
    color='skyblue',
    edgecolor='black',
    weights=[1/len(df)] * len(df)
)
axes[0].set_title('Polarité des sentiments (TextBlob)')
axes[0].set_xlabel('Polarité')
axes[0].set_ylabel('Proportion')
axes[0].grid(True)

# VADER
axes[1].hist(
    df['vader_score'],
    bins=10,
    color='lightgreen',
    edgecolor='black',
    weights=[1/len(df)] * len(df)
)
axes[1].set_title('Polarité des sentiments (VADER)')
axes[1].set_xlabel('Score compound')
axes[1].set_ylabel('Proportion')
axes[1].grid(True)

plt.tight_layout()
plt.show()
pd.set_option('display.max_colwidth', None)
tweets_positifs = df[(df['vader_score'] >= 0.05) & (df['sentiment_polarity'] >= 0.05)]
tweets_negatifs = df[(df['vader_score'] <= -0.05) & (df['sentiment_polarity'] <= -0.05)]

tweets_non_classes = df[(df['vader_score'] > 0.05) & (df['sentiment_polarity'] < -0.05) |
                    (df['sentiment_polarity'] > 0.05) & (df['sentiment_polarity'] < -0.05)]
tweets_neutres = df.drop(
    tweets_positifs.index.union(tweets_negatifs.index).union(tweets_non_classes.index)
)

tweets_positifs.to_csv("tweets_positifs.csv", index=False)
tweets_negatifs.to_csv("tweets_negatifs.csv", index=False)
tweets_neutres.to_csv("tweets_neutres.csv", index=False)
tweets_non_classes.to_csv("tweets_non_classes.csv", index=False)

tweets_positifs.to_excel("tweets_positifs.xlsx", index=False)
tweets_negatifs.to_excel("tweets_negatifs.xlsx", index=False)
tweets_neutres.to_excel("tweets_neutres.xlsx", index=False)
tweets_non_classes.to_excel("tweets_non_classes.xlsx", index=False)