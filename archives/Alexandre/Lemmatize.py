import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Télécharger les ressources nécessaires une seule fois
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')

# Détection du type grammatical pour meilleure lemmatisation
from nltk.corpus import wordnet
from nltk import pos_tag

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
        return wordnet.NOUN  # par défaut

lemmatizer = WordNetLemmatizer()

# Charger le fichier CSV
df = pd.read_csv("./Alexandre/mots_sentiments_uniques_avec_point_virgule.csv", sep=";")

# Lemmatisation des mots
def lemmatize_word(word):
    pos = pos_tag([word])[0][1]
    wordnet_pos = get_wordnet_pos(pos)
    return lemmatizer.lemmatize(word, pos=wordnet_pos)

df['lemme'] = df['Mot'].apply(lemmatize_word)

# Sauvegarder le résultat
output_path = "./Alexandre/mots_lemmatise_avec_sentiment.csv"
df.to_csv(output_path, sep=';', index=False)