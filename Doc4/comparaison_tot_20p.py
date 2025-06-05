import pandas as pd

###20 pourcent

fichier_Aurore = pd.read_csv('./Doc4/resultats_tweets_sentiments_20p.csv', sep=";")
Label_Aurore = fichier_Aurore['Sentiment'].tolist()
tweets = fichier_Aurore['Original'].tolist()
tweets_cleaned = fichier_Aurore['Cleaned'].tolist()
id = fichier_Aurore['ID'].tolist()

#######tous les tweets

fichier_Alex = pd.read_csv("./Doc4/resultats_tweets_sentiments.csv", sep=";")
Label_Alex = fichier_Alex['Sentiment'].tolist()




####### Dans cette partie, on a comparé entre les 3 méthodes sans prendre aucune référence
####### Donc sans poids

def classifier_labels(liste1, liste2):
    resultat = []

    for m, a in zip(liste1, liste2):

        if m == a == POS:
            resultat.append(1)
        elif m == a == NEG:
            resultat.append(-1)
        elif m ==a == NEU :
            resultat.append(0)
        else:
            resultat.append(10)
            print("DESACCORD : "+ str(a)+str(m))
    return resultat

Labels = classifier_labels(Label_Aurore, Label_Alex)

######## Fin classification "######"
"""
#### comparaison entre les métodes avec la méthode manuelle comme référence
#### Donne finalement un tableu avec combien de faux/vrai pour chaque tweet
def comparaison():
    tableau = [
        [''   ,  'M_Ahmed','M_Axel'],
        ['faux 1',   0    ,   0],
        ['vrai 1',   0    ,   0],
        ['faux 0',   0    ,   0],
        ['vrai 0',   0    ,   0],
        ['faux -1',  0    ,   0],
        ['vrai -1',  0    ,   0]
    ]

    for i in range(len(tweets_cleaned)):
        if Label_Manuel[i] == 1:
            if Label_Ahmed[i] == 1:
                tableau[2][1] += 1
            elif Label_Ahmed[i] !=1:
                tableau[1][1] += 1
            if Label_Axel[i] == 1:
                tableau[2][2] += 1
            elif Label_Axel[i] != 1:
                tableau[1][2] += 1       
        if Label_Manuel[i] == 0:
            if Label_Ahmed[i] == 0:
                tableau[4][1] += 1
            elif Label_Ahmed[i] != 0:
                tableau[3][1] += 1
            if Label_Axel[i] == 0:
                tableau[4][2] += 1
            elif Label_Axel[i] != 0:
                tableau[3][2] += 1                   
        if Label_Manuel[i] == -1:
            if Label_Ahmed[i] == -1:
                tableau[6][1] += 1
            elif Label_Ahmed[i] != -1:
                tableau[5][1] += 1
            if Label_Axel[i] == -1:
                tableau[6][2] += 1
            elif Label_Axel[i] != -1:
                tableau[5][2] += 1   
    return tableau

tableau = comparaison()
for ligne in tableau:
    print(ligne)
    
def donner_des_poids(tableau):
    ref_pos = 0
    ref_neu = 0
    ref_neg = 0
    for i in range(len(Label_Manuel)):
        if Label_Manuel[i] == -1:
            ref_neg += 1
        elif Label_Manuel[i] ==0:
            ref_neu += 1
        else:
            ref_pos += 1 
    
    pourcentage_vrai_1_Ah = (tableau[2][1] / ref_pos)
    pourcentage_faux_1_Ah = (tableau[1][1] / ref_pos)
    pourcentage_vrai_0_Ah = (tableau[4][1] / ref_pos)
    pourcentage_faux_0_Ah = (tableau[3][1]/ ref_pos)
    pourcentage_vrai_m1_Ah = (tableau[6][1]/ ref_pos)
    pourcentage_faux_m1_Ah = (tableau[5][1]/ ref_pos)
    pourcentage_vrai_1_Ax = (tableau[2][2]/ ref_pos)
    pourcentage_faux_1_Ax = (tableau[1][2]/ ref_pos)
    pourcentage_vrai_0_Ax = (tableau[4][2]/ ref_pos)
    pourcentage_faux_0_Ax = (tableau[3][2]/ ref_pos)
    pourcentage_vrai_m1_Ax = (tableau[6][2]/ ref_pos)
    pourcentage_faux_m1_Ax = (tableau[5][2]/ ref_pos)
    #Labels = []
    
    #print()
    #for i in range(len(tweets_cleaned)):
     #   if 
        

#print(donner_des_poids(tableau= comparaison()))
        

##### Fin comparaison ####




data = []
data = list(zip(id, tweets, tweets_cleaned,Labels))
df = pd.DataFrame(data)
df.to_csv('data.csv', index=False, header=False)

"""

"""
diff =  0
pareil = 0

for mot1, mot2 in zip(Label_Axel, Label_Manuel):
    if mot1 == mot2:
        print(f"✔️ Même mot : {mot1}")
        pareil += 1
    else:
        print(f"❌ Différent : {mot1} ≠ {mot2}")
        diff += 1
        
print(pareil, diff)

"""
##############
"""neu_Ah = 0
neu_Ax = 0
for i in Label_Manuel:
    if i == 0:
        neu_Ah += 1
        
for i in Label_Axel:
    if i == 0:
        neu_Ax += 1
    
#print(neu_Ax,neu_Ah)"""

###############

#print(resultats)
#nombre_mixed = resultats.count("mixed_0_1_-1")
#print(f"Nombre de mixed_0_1_-1 : {nombre_mixed}")