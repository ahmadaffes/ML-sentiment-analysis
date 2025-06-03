import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from collections import Counter
from gensim.models import Word2Vec, word2vec
import numpy as np
import re 

#df = pd.read_csv("database.csv")
df = pd.read_csv("resultats_sentiments.csv", sep=";")
df = df.dropna(subset=['Sentiment'])

sentiment_map = {'NEU': 0, 'POS': 1, 'NEG': -1}
df['label'] = df['Sentiment'].map(sentiment_map)

#meilleur: 
'''rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,               # ← limite la profondeur de chaque arbre
    min_samples_split=4,       # ← au moins 10 échantillons pour diviser un noeud
    min_samples_leaf=2,         # ← au moins 5 échantillons par feuille
    max_features='sqrt',        # ← moins de features à chaque split (plus de diversité)
    class_weight= class_weight,
    random_state=42
)'''

'''
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['Cleaned'])
tfidf_feature_names = tfidf.get_feature_names_out()

tfidf_vocab = {word: idx for idx, word in enumerate(tfidf_feature_names)}

# 3. Fonction de moyenne pondérée par tfidf

def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())
sentences = [doc.split() for doc in df['Cleaned']]
w2v_model = Word2Vec(
    sentences,
    vector_size=100,   # dimension des vecteurs
    window=5,          # taille de la fenêtre de contexte
    min_count=1,       # ignorer les mots qui apparaissent moins de 1 fois (ici on garde tous)
    workers=4,         # nombre de threads parallèles
    seed=42            # pour reproductibilité
)

def document_vector_tfidf(doc):
    words = tokenize(doc)
    word_vecs = []
    weights = []
    for word in words:
        if word in w2v_model.wv and word in tfidf_vocab:
            vec = w2v_model.wv[word]
            tfidf_idx = tfidf_vocab[word]
            tfidf_weight = tfidf_matrix[df.index[df['Cleaned'] == doc][0], tfidf_idx]
            word_vecs.append(vec * tfidf_weight)
            weights.append(tfidf_weight)
    if len(word_vecs) == 0:
        return np.zeros(w2v_model.vector_size)
    else:
        return np.sum(word_vecs, axis=0) / np.sum(weights)
# Exemple d'application pour obtenir X
X = np.array(df['Cleaned'].apply(document_vector_tfidf).tolist())
'''


# Vectorisation TF-IDF
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df['Cleaned']).toarray()


y = df['label']

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

counts = Counter(y_train)
total = sum(counts.values())

proportions = {cls: count / total for cls, count in counts.items()}
class_weight = {cls: 1.0 / prop for cls, prop in proportions.items()}
class_weight[1.0] = class_weight[1.0]
# Modèle Random Forest avec pondération équilibrée
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,               # ← limite la profondeur de chaque arbre
    min_samples_split=4,       # ← au moins 10 échantillons pour diviser un noeud
    min_samples_leaf=2,         # ← au moins 5 échantillons par feuille
    max_features='sqrt',        # ← moins de features à chaque split (plus de diversité)
    class_weight= class_weight,
    random_state=42
)
rf.fit(X_train, y_train)

# Prédictions
y_pred = rf.predict(X_test)


# Évaluation sur le jeu de test
print("=== Évaluation sur le jeu de TEST ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))

cm_test = confusion_matrix(y_test, y_pred, labels=[-1, 0, 1])
disp_test = ConfusionMatrixDisplay(confusion_matrix=cm_test, display_labels=["Negatif (-1)", "Neutre (0)", "Positif (1)"])
disp_test.plot(cmap=plt.cm.Blues)
plt.title("Matrice de confusion - Jeu de test")

# Évaluation sur le jeu d'entraînement
y_train_pred = rf.predict(X_train)

print("\n=== Évaluation sur le jeu d'ENTRAÎNEMENT ===")
print("Accuracy:", accuracy_score(y_train, y_train_pred))
print(classification_report(y_train, y_train_pred, digits=3))

cm_train = confusion_matrix(y_train, y_train_pred, labels=[-1, 0, 1])
disp_train = ConfusionMatrixDisplay(confusion_matrix=cm_train, display_labels=["Negatif (-1)", "Neutre (0)", "Positif (1)"])
disp_train.plot(cmap=plt.cm.Greens)
plt.title("Matrice de confusion - Jeu d'entraînement")
plt.show()