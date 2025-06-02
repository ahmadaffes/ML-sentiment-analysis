from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from nltk.stem import WordNetLemmatizer
import re
import nltk

def vectorize(data, tfidf_vect_fit=None):
    if tfidf_vect_fit is None:
        tfidf_vect_fit = TfidfVectorizer()
        X_tfidf = tfidf_vect_fit.fit_transform(data)
    else:
        X_tfidf = tfidf_vect_fit.transform(data)
    
    words = tfidf_vect_fit.get_feature_names_out()  
    X_tfidf_df = pd.DataFrame(X_tfidf.toarray(), columns=words)
    
    return X_tfidf_df, tfidf_vect_fit

df = pd.read_csv('RihannaConcert2016En.txt')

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
print(df.head())

X_tfidf_df, tfidf_vect_fit = vectorize(df['cleaned_text'])

print(X_tfidf_df.head())
# algo sur internet
# --> obtient résultats pour apprentissage algo / autre dataset pour tester / 


