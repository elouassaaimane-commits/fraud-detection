import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split

SEUIL_PSI = 0.2  # PSI >= 0,2 : dérive significative (règle usuelle)
os.makedirs("results", exist_ok=True)

# ---------- 1. Données de référence (celles de l'entraînement) ----------
df = pd.read_csv("data/creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]
X_train, X_test, _, _ = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
ref = X_train.sample(min(50000, len(X_train)), random_state=0)

# ---------- 2. Deux lots « de production » ----------
lot_normal = X_test.sample(5000, random_state=1)
lot_derive = X_test.sample(5000, random_state=2).copy()
# on simule un changement de comportement des clients / des fraudeurs
lot_derive["Amount"] *= 3
lot_derive["V1"] += 1.5
lot_derive["V3"] -= 1.5
lot_derive["V4"] += 1.0
lot_derive["V14"] -= 2.0


# ---------- 3. Indicateurs de dérive ----------
def psi(a, b, bins=10):
    bords = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    bords[0], bords[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(a, bords)[0] / len(a), 1e-4, None)
    q = np.clip(np.histogram(b, bords)[0] / len(b), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def analyser(lot, nom):
    lignes = []
    for col in ref.columns:
        ks = ks_2samp(ref[col], lot[col])
        v = psi(ref[col].values, lot[col].values)
        lignes.append(
            {
                "lot": nom,
                "variable": col,
                "psi": round(v, 4),
                "ks": round(float(ks.statistic), 4),
                "derive": v >= SEUIL_PSI,
            }
        )
    return pd.DataFrame(lignes)


res_n = analyser(lot_normal, "Lot normal")
res_d = analyser(lot_derive, "Lot avec dérive")
res = pd.concat([res_n, res_d], ignore_index=True)
res.to_csv("results/monitoring_derive.csv", index=False)

# ---------- 4. Surveillance du score du modèle ----------
modele = joblib.load("models/model_rf.joblib")


def taux_alertes(lot):
    return float((modele.predict_proba(lot)[:, 1] >= 0.5).mean())


print("=== Surveillance de la dérive des données ===")
for nom, r, lot in (("Lot normal", res_n, lot_normal), ("Lot avec dérive", res_d, lot_derive)):
    n = int(r["derive"].sum())
    print(f"{nom:16s}: dérive sur {n}/{len(r)} variables | "
          f"PSI max = {r['psi'].max():.2f} ({r.loc[r['psi'].idxmax(), 'variable']}) | "
          f"taux d'alertes du modèle = {taux_alertes(lot) * 100:.2f} %")
print("\nVariables en dérive (lot avec dérive) :")
print(res_d[res_d["derive"]].sort_values("psi", ascending=False)[["variable", "psi", "ks"]].to_string(index=False))

# ---------- 5. Graphiques ----------
fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])

ax = fig.add_subplot(gs[0, :])
x = np.arange(len(ref.columns))
ax.bar(x - 0.2, res_n["psi"], 0.4, label="Lot normal", color="#2E75B6")
ax.bar(x + 0.2, res_d["psi"], 0.4, label="Lot avec dérive", color="#ED7D31")
ax.axhline(SEUIL_PSI, color="#C00000", ls="--", lw=1.4, label=f"Seuil de dérive (PSI = {SEUIL_PSI})")
ax.set_xticks(x)
ax.set_xticklabels(ref.columns, rotation=60, fontsize=8.5)
ax.set_ylabel("PSI")
ax.set_title("Indice de stabilité de population (PSI) par variable", fontweight="bold")
ax.legend()

for k, col in enumerate(["V14", "V1"]):
    a = fig.add_subplot(gs[1, k])
    bornes = (ref[col].quantile(0.005), ref[col].quantile(0.995))
    a.hist(ref[col], bins=50, range=bornes, density=True, alpha=0.5, label="Référence (entraînement)", color="#7F7F7F")
    a.hist(lot_normal[col], bins=50, range=bornes, density=True, histtype="step", lw=1.6, label="Lot normal", color="#2E75B6")
    a.hist(lot_derive[col], bins=50, range=bornes, density=True, histtype="step", lw=1.6, label="Lot avec dérive", color="#ED7D31")
    a.set_title(f"Distribution de {col}", fontweight="bold")
    a.legend(fontsize=8)

plt.tight_layout()
plt.savefig("results/monitoring_derive.png", dpi=150)
print("\nRésultats enregistrés : results/monitoring_derive.csv et results/monitoring_derive.png")