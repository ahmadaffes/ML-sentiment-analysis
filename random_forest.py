import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np

df = pd.read_csv("database.csv")
df = df.dropna(subset=['label'])

# Vectorisation TF-IDF
tfidf = TfidfVectorizer(max_features=4000)
X = tfidf.fit_transform(df['cleaned_text']).toarray()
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
    n_estimators=200,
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