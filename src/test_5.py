import pandas as pd
import requests
from sklearn.model_selection import train_test_split

URL = "http://localhost:8000/predict"

print("Chargement des données...")
df = pd.read_csv("data/creditcard.csv")
print("Données chargées :", df.shape)

X = df.drop("Class", axis=1)
y = df["Class"]
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Split terminé, envoi à l'API...")


def tester(X5, y5, titre):
    rep = requests.post(
        URL, json={"donnees": X5.to_dict(orient="records")}, timeout=60
    ).json()["predictions"]
    res = pd.DataFrame(
        {
            "Montant": X5["Amount"].values,
            "Réel": ["Fraude" if v == 1 else "Normal" for v in y5],
            "Prédit": ["Fraude" if r["fraude"] else "Normal" for r in rep],
            "Probabilité": [r["probabilite"] for r in rep],
        },
        index=X5.index,
    )
    print("\n" + titre)
    print(res.to_string())


# 1) les 5 premiers paiements du jeu de test
tester(X_test.head(5), y_test.head(5), "5 premiers paiements du jeu de test")

# 2) 2 fraudes + 3 paiements normaux
idx = list(y_test[y_test == 1].index[:2]) + list(y_test[y_test == 0].index[:3])
tester(X_test.loc[idx], y_test.loc[idx], "2 fraudes + 3 paiements normaux")