import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np
from sklearn.model_selection import GridSearchCV
from gensim.models import Word2Vec, word2vec
import re 

#df = pd.read_csv("database.csv")
df = pd.read_csv("resultats_sentiments.csv", sep=";")
df = df.dropna(subset=['Sentiment'])

sentiment_map = {'NEU': 0, 'POS': 1, 'NEG': -1}
df['label'] = df['Sentiment'].map(sentiment_map)
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df['Cleaned']).toarray()
y = df['label']

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

counts = Counter(y_train)
total = sum(counts.values())

proportions = {cls: count / total for cls, count in counts.items()}
class_weight = {cls: 1.0 / prop for cls, prop in proportions.items()}

param_grid = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [6, 8, 10, 15],
    'min_samples_split': [4, 6, 10, 12],
    'min_samples_leaf': [2, 4, 6, 8],
    'max_features': ['sqrt', 'log2']
}

# Initialiser le classifieur avec class_weight et random_state fixes
rf = RandomForestClassifier(class_weight=class_weight, random_state=42)

# Configurer GridSearchCV avec validation croisée 5-fold sur TRAIN
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=2
)

# Entraîner uniquement sur X_train, y_train
grid_search.fit(X_train, y_train)

# Afficher meilleurs paramètres et score CV
print("Meilleurs paramètres :", grid_search.best_params_)
print("Meilleur score F1 weighted en validation croisée :", grid_search.best_score_)

# Évaluer sur le jeu TEST avec le meilleur modèle
best_rf = grid_search.best_estimator_
y_pred_test = best_rf.predict(X_test)

print("\n=== Évaluation finale sur le jeu TEST ===")
print("Accuracy:", accuracy_score(y_test, y_pred_test))
print(classification_report(y_test, y_pred_test, digits=3))