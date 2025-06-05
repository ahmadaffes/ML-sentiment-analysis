import pandas as pd


###Importation des fichir csv et excel 


fichier_TextBlob = pd.read_excel('Labeling_TextBlob.xlsx', engine='openpyxl')
Label_M2 = fichier_TextBlob['label'].tolist()
tweets = fichier_TextBlob['x'].tolist()
tweets_cleaned = fichier_TextBlob['cleaned_text'].tolist()
id = fichier_TextBlob['Unnamed: 0'].tolist()

#######

fichier_VADER = pd.read_csv('Labeling_VADER.csv', header=None)
Label_M1 = fichier_VADER.iloc[:, 1].tolist()

#######

fichier_Manuel = pd.read_excel("Label_Alex.xlsx", header=None)
Label_Manuel = fichier_Manuel.iloc[:, 1].tolist()
for i in range(len(Label_Manuel)):
    if Label_Manuel[i] == 'NEG':
        Label_Manuel[i] = -1
    elif Label_Manuel[i] =='NEU':
        Label_Manuel[i] = 0
    else:
        Label_Manuel[i] = 1 




####### Dans cette partie, on a comparé entre les 3 méthodes sans prendre aucune référence
####### Donc sans poids

def classifier_labels(liste1, liste2, liste3):
    resultat = []

    for m, a, h in zip(liste1, liste2, liste3):
        total = m + a + h

        if m == a == h == 1:                        ## Si toutes les méthodes donnent le même résultat
            resultat.append("Tres_pos")
        elif [m, a, h].count(1) == 2:               ## Si deux méthodes donnent le même résultat 
            resultat.append("pos")
        elif m == a == h == -1:                     ## Si toutes les méthodes donnent le même résultat
            resultat.append("Tres_neg")
        elif [m, a, h].count(-1) == 2:
            resultat.append("neg")
        elif sorted([m, a, h]) == [-1, 0, 1]:       ## Si toutes les méthods sont différentes
            # Il y a un -1, un 0 et un 1
            resultat.append("mixed_0_1_-1")
        else:
            resultat.append("neutre")

    return resultat

#Labels = classifier_labels(Label_Manuel, Label_M2, Label_M1)

######## Fin classification "######"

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
            if Label_M1[i] == 1:
                tableau[2][1] += 1
            elif Label_M1[i] !=1:
                tableau[1][1] += 1
            if Label_M2[i] == 1:
                tableau[2][2] += 1
            elif Label_M2[i] != 1:
                tableau[1][2] += 1       
        if Label_Manuel[i] == 0:
            if Label_M1[i] == 0:
                tableau[4][1] += 1
            elif Label_M1[i] != 0:
                tableau[3][1] += 1
            if Label_M2[i] == 0:
                tableau[4][2] += 1
            elif Label_M2[i] != 0:
                tableau[3][2] += 1                   
        if Label_Manuel[i] == -1:
            if Label_M1[i] == -1:
                tableau[6][1] += 1
            elif Label_M1[i] != -1:
                tableau[5][1] += 1
            if Label_M2[i] == -1:
                tableau[6][2] += 1
            elif Label_M2[i] != -1:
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
    
    #Dans cette partie on Compare entre les deux méthodes M1 et M2 et on renvoie 
    #la plus proche de la méthod Manuelle
    
    Labels = []                     
    for i,j in zip(Label_M1,Label_M2):
        
        if i == 1 and j == 0:
            if pourcentage_vrai_1_Ah > pourcentage_vrai_0_Ax:
                Labels.append(i)
            else:
                Labels.append(j)
        elif i == 0 and j == 1:
            if pourcentage_vrai_0_Ah > pourcentage_vrai_1_Ax:
                Labels.append(i)
            else:
                Labels.append(j)            
        
        elif i == 0 and j == -1:
            if pourcentage_vrai_0_Ah > pourcentage_vrai_m1_Ax:
                Labels.append(i)
            else:
                Labels.append(j)
        elif i == -1 and j == 0:
            if pourcentage_vrai_m1_Ah > pourcentage_vrai_0_Ax:
                Labels.append(i)
            else:
                Labels.append(j)       
            
        elif (i != j ) and i != 0:
            Labels.append("mixed")
            #print('test')
        else:
            Labels.append(i)
            #print('test')
    return Labels    
                
    
Labels = donner_des_poids(tableau)  
    
       

##### Fin comparaison ####




data = []
data = list(zip(id, tweets, tweets_cleaned,Labels))
df = pd.DataFrame(data)
df.to_csv('data.csv', index=False, header=False)



"""
diff =  0
pareil = 0

for mot1, mot2 in zip(Label_M2, Label_Manuel):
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
        
for i in Label_M2:
    if i == 0:
        neu_Ax += 1
    
#print(neu_Ax,neu_Ah)"""

###############

#print(resultats)
#nombre_mixed = resultats.count("mixed_0_1_-1")
#print(f"Nombre de mixed_0_1_-1 : {nombre_mixed}")