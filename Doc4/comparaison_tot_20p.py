import pandas as pd

###20 pourcent

#fichier_Aurore = pd.read_csv('/content/drive/MyDrive/csv/resultats_tweets_sentiments_20p.csv', sep=';')
fichier_Aurore = pd.read_csv('./Doc4/resultats_tweets_sentiments_20p.csv', sep=';')
Label_Aurore = fichier_Aurore['Sentiment'].tolist()
tweets = fichier_Aurore['Original'].tolist()
tweets_cleaned = fichier_Aurore['Cleaned'].tolist()
id = fichier_Aurore['ID'].tolist()

#######tous les tweets

#fichier_Alex = pd.read_csv("/content/drive/MyDrive/csv/resultats_tweets_sentiments.csv", sep=';')
fichier_Alex = pd.read_csv("./Doc4/resultats_tweets_sentiments.csv", sep=';')
Label_Alex = fichier_Alex['Sentiment'].tolist()




####### Dans cette partie, on a comparé entre les 3 méthodes sans prendre aucune référence
####### Donc sans poids

def classifier_labels(liste1, liste2):
    resultat = []
    nb_desaccord = 0

    for m, a in zip(liste1, liste2):

        if m == a == 'POS':
            resultat.append(1)
        elif m == a == 'NEG':
            resultat.append(-1)
        elif m ==a == 'NEU' :
            resultat.append(0)
        else:
            resultat.append('_')
            nb_desaccord += 1
            print("DESACCORD : "+ str(a)+str(m))
            print()
    print(nb_desaccord)
    return resultat

Labels = classifier_labels(Label_Aurore, Label_Alex)