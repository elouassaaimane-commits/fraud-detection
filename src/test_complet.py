import os
import time
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

URL = "http://localhost:8000/predict"
TAILLE_LOT = 2000

df = pd.read_csv("data/creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Jeu de test :", X_test.shape, "| fraudes :", int(y_test.sum()))

preds, probas = [], []
debut = time.time()
for i in range(0, len(X_test), TAILLE_LOT):
    lot = X_test.iloc[i : i + TAILLE_LOT]
    rep = requests.post(
        URL, json={"donnees": lot.to_dict(orient="records")}, timeout=120
    ).json()["predictions"]
    preds += [int(r["fraude"]) for r in rep]
    probas += [r["probabilite"] for r in rep]
    print(f"  {min(i + TAILLE_LOT, len(X_test))}/{len(X_test)} paiements analysés")
print(f"Terminé en {time.time() - debut:.1f} s\n")

print(classification_report(y_test, preds, digits=3))
cm = confusion_matrix(y_test, preds)
print(cm)
print("AUC-PR :", round(average_precision_score(y_test, probas), 3))

os.makedirs("results", exist_ok=True)
pd.DataFrame(
    {"vrai": y_test.values, "predit": preds, "probabilite": probas}, index=X_test.index
).to_csv("results/predictions_api.csv")

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(
            j, i, f"{cm[i, j]:,}".replace(",", " "), ha="center", va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12,
        )
ax.set_xticks([0, 1])
ax.set_xticklabels(["Normal", "Fraude"])
ax.set_yticks([0, 1])
ax.set_yticklabels(["Normal", "Fraude"])
ax.set_xlabel("Prédit")
ax.set_ylabel("Réel")
ax.set_title("Matrice de confusion (via l'API)")
plt.tight_layout()
plt.savefig("results/matrice_confusion_api.png", dpi=150)
print("Résultats enregistrés dans le dossier results/")