from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet
import nltk
import pandas as pd
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

# Fonction pour mapper les POS tags de nltk vers ceux de WordNet
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # Par défaut
# Charger le fichier Excel
import pandas as pd

df = pd.read_csv("./Rihanna/mots_lemmatise_avec_sentiment.csv", sep=";")  # ou "," si ce n’est pas un CSV avec des points-virgules
# Extraire la colonne "mot" sous forme de liste
mots = df["Mot"].dropna().tolist()

# Supprimer les doublons pour le traitement
mots_uniques = list(set(mots))

# POS tagging + lemmatisation
lemmatized_words = {}
for word, tag in pos_tag(mots_uniques):
    pos = get_wordnet_pos(tag)
    lemma = lemmatizer.lemmatize(word, pos)
    lemmatized_words[word] = lemma

# Lemmatiser les mots
lemmatized = [lemmatizer.lemmatize(word) for word in lemmatized_words.values()]

# Création du DataFrame
df_lemmatized = pd.DataFrame({
    "Mot": lemmatized_words.keys(),
    "Lemme": lemmatized
}).sort_values(by="Mot").reset_index(drop=True)

# Sauvegarder en CSV
output_path = "mots_lemmatise.csv"
df_lemmatized.to_csv(output_path, index=False, sep=";")