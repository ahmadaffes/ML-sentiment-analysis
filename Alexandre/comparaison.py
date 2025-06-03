import pandas as pd

# Exemple : création de 3 DataFrames
df1 = pd.DataFrame({'docID': [1, 2, 3], 'label': ['positif', 'négatif', 'positif']})
df2 = pd.DataFrame({'docID': [1, 2, 3], 'label': ['positif', 'positif', 'positif']})
df3 = pd.DataFrame({'docID': [1, 2, 3], 'label': ['négatif', 'négatif', 'positif']})

# Fusionner tous les DataFrames sur 'docID'
dfs = [df1, df2, df3]
merged = dfs[0].copy()
for i, df in enumerate(dfs[1:], start=2):
    merged = merged.merge(df, on='docID', suffixes=(f'_df{i-1}', f'_df{i}'))

# Pour que les colonnes soient nommées clairement
merged.columns = ['docID'] + [f'label_df{i+1}' for i in range(len(dfs))]

# Ajouter une colonne de comparaison : True si tous les labels sont identiques
merged['labels_identiques'] = merged.iloc[:, 1:].nunique(axis=1) == 1

# Afficher les résultats
print(merged)