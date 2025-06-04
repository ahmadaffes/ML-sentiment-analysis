import pandas as pd


df = pd.read_excel('Labeling_Axel.xlsx', engine='openpyxl')

Label_Axel = df['label'].tolist()


tweets = df['x'].tolist()

tweets_cleaned = df['cleaned_text'].tolist()

#################


df = pd.read_csv('Labelling_Ahmed.csv', header=None)

Label_Ahmed = df.iloc[:, 1].tolist()


############


df = pd.read_excel("Label_Alex.xlsx", header=None)

Label_Manuel = df.iloc[:, 1].tolist()


for i in range(len(Label_Manuel)):
    if Label_Manuel[i] == 'NEG':
        Label_Manuel[i] = -1
    elif Label_Manuel[i] =='NEU':
        Label_Manuel[i] = 0
    else:
        Label_Manuel[i] = 1 

############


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


def classifier_labels(liste1, liste2, liste3):
    resultat = []

    for m, a, h in zip(liste1, liste2, liste3):
        total = m + a + h

        if m == a == h == 1:
            resultat.append("Tres_pos")
        elif [m, a, h].count(1) == 2:
            resultat.append("pos")
        elif m == a == h == -1:
            resultat.append("Tres_neg")
        elif [m, a, h].count(-1) == 2:
            resultat.append("neg")
        elif sorted([m, a, h]) == [-1, 0, 1]:
            # Il y a un -1, un 0 et un 1
            resultat.append("mixed_0_1_-1")
        else:
            resultat.append("neutre")

    return resultat


df = pd.read_excel('Labeling_Axel.xlsx', engine='openpyxl')

Labels = classifier_labels(Label_Manuel, Label_Axel, Label_Ahmed)

id = df['Unnamed: 0'].tolist()

tweets = df['x'].tolist()

tweets_cleaned = df['cleaned_text'].tolist()

data = []

for i in range(len(id)):
    data.append([id[i],tweets[i],tweets_cleaned[i],Labels[i]])
    

df = pd.DataFrame(data)
df.to_csv('data.csv', index=False, header=False)


#print(resultats)
#nombre_mixed = resultats.count("mixed_0_1_-1")
#print(f"Nombre de mixed_0_1_-1 : {nombre_mixed}")