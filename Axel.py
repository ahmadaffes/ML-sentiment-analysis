import pandas as pd
from textblob import TextBlob
import re
from nltk.stem import WordNetLemmatizer
from collections import defaultdict
import nltk
from nltk.corpus import stopwords

nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')
stopwords_en = set(stopwords.words('english'))

# Charger le fichier
df = pd.read_csv('CorpusEventTwitter/RihannaConcert2016En.txt')

lemmatizer = WordNetLemmatizer()

# Nettoyage des textes
def clean_text(text):
    text = re.sub(r"http\S+|@\S+|#\S+", "", text)  
    text = re.sub(r"[^\w\s]", "", text)  
    text = text.lower()  
    text = re.sub(r"\d+", "", text)
    words = text.split()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(lemmatized_words)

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

# Afficher les résultats
print(df['sentiment_polarity'])
print(index_inverse.head())

