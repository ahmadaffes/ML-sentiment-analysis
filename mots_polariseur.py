test = ["mot1", "mot2", "mot3"]



##### Input ####
mots_polarise = []

def test_input(str):
    mots_corrects = ["NEU","POS1","NEG1","NEG2","POS2"]
    if str not in mots_corrects:
        return False
    else:
        return True

for i in test:
    while True:
        m = input("le mot : {} est il positive, negative ou neutre : ".format(i))
        test_bool = test_input(m)
        if test_bool == True:
            break
        else:
            print("faut taper neu, pos ou neg")
    mots_polarise.append([i,m])
    
#### Fin Input###

    
###Écriture dans le fichier ####
import csv 

with open('resultats.csv', mode='w', newline='', encoding='utf-8') as fichier:
    writer = csv.writer(fichier)
    writer.writerows(mots_polarise)    


