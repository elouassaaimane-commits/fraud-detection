# Détection de fraude bancaire – chaîne DataOps / MLOps

![CI](https://github.com/elouassaaimane-commits/fraud-detection/actions/workflows/ci.yml/badge.svg)

Projet intégrateur DataOps & MLOps (Master IA embarquée). Le projet détecte les paiements par carte frauduleux
et met en place toute la chaîne autour du modèle : données versionnées, expériences tracées, API, interface,
simulation en temps réel, Docker, intégration continue et surveillance de la dérive des données.

**Auteure :** Iman El Ouassa

## Résultats

Jeu de test : 56 962 paiements, dont 98 fraudes (0,17 % de fraudes). Modèle retenu : Random Forest
(`class_weight="balanced"`), comparé à une régression logistique.

| Indicateur (classe fraude) | Notebook | Via l'API |
|---|---|---|
| Précision | 0,906 | 0,897 |
| Rappel | 0,786 | 0,796 |
| F1-score | 0,842 | 0,843 |
| AUC-PR | 0,863 | 0,863 |

> L'exactitude (accuracy) n'est pas utilisée : avec 99,83 % de paiements normaux, elle est trompeuse.
> Le petit écart entre notebook et API vient de deux paiements dont la probabilité vaut exactement 0,5
> (l'API classe `>= 0,5` en fraude).

## Architecture

```
Kaggle (CSV) --> Git + DVC --> Notebook (EDA, entraînement) --> MLflow (suivi)
                                        |
                                 models/model_rf.joblib
                                        |
        Streamlit (interface, simulation) --HTTP /predict--> API FastAPI (Docker)
                                                                    ^
                 GitHub Actions (tests + build Docker)  ------------+
                 Monitoring (PSI + KS) ------------- surveille les données
```

## Structure du dépôt

```
.github/workflows/ci.yml   pipeline GitHub Actions (tests, puis build Docker)
data/
  creditcard.csv.dvc       pointeur DVC du jeu de données (le CSV n'est pas dans Git)
  test_holdout.csv         598 paiements issus du jeu de TEST (98 fraudes) pour les tests
  simulation.csv           200 paiements pour la simulation
models/model_rf.joblib     modèle retenu (5,3 Mo)
notebooks/                 exploration et entraînement
src/
  api.py                   API FastAPI (validation des colonnes)
  app.py                   interface Streamlit (chargement d'un CSV)
  simulation.py            simulation en temps réel
  preparer_holdout.py      génère data/test_holdout.csv
  preparer_simulation.py   génère data/simulation.csv
  test_5.py, test_complet.py   tests de l'API (cinq paiements, jeu de test complet)
  monitoring.py            dérive des données (PSI, KS)
tests/test_api.py          tests automatisés (pytest)
results/                   prédictions, matrices de confusion, graphiques
Dockerfile, requirements-api.txt, requirements.txt, pytest.ini
```

## Démarrage rapide

```powershell
git clone https://github.com/elouassaaimane-commits/fraud-detection.git
cd fraud-detection
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Lancer l'API

```powershell
python -m uvicorn src.api:app --reload
```

Documentation interactive : <http://localhost:8000/docs>

Exemple d'appel :

```python
import pandas as pd, requests

X = pd.read_csv("data/test_holdout.csv").drop(columns=["Class"]).head(3)
r = requests.post("http://localhost:8000/predict", json={"donnees": X.to_dict(orient="records")})
print(r.json())   # {"predictions": [{"fraude": false, "probabilite": 0.0}, ...]}
```

L'API vérifie les données reçues et répond **422** avec un message clair si la liste est vide, si des colonnes
manquent ou sont en trop (le détail liste les colonnes concernées), si une valeur n'est pas numérique ou est
manquante, ou si la requête dépasse 10 000 paiements.

### Interface et simulation

```powershell
streamlit run src/app.py          # charger un CSV de paiements (ex. data/test_holdout.csv)
streamlit run src/simulation.py   # flux de paiements en temps réel (l'API doit tourner)
```

### Docker

```powershell
docker build -t fraud-api .
docker run --name fraud-api -p 8000:8000 fraud-api
```

## Données

Le jeu de données **n'est pas stocké dans Git** (144 Mo). Pour le reproduire :

1. Télécharger `creditcard.csv` sur Kaggle : <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
   et le placer dans `data/`.
2. Vérifier que le fichier est exactement celui du projet (empreinte enregistrée dans `data/creditcard.csv.dvc`) :

   ```powershell
   dvc status        # « Data and pipelines are up to date » si le fichier est identique
   ```

> Le stockage DVC (`dvc remote`) de l'auteure est un dossier local (`C:\dvc-storage`) : `dvc pull` ne fonctionne
> donc que sur sa machine. Pour tout autre poste, utiliser le téléchargement Kaggle ci-dessus.

## Tests

```powershell
python -m pytest -v
```

Les tests utilisent `data/test_holdout.csv`, constitué **uniquement de paiements du jeu de test** (jamais vus à
l'entraînement). Ce fichier est déjà dans le dépôt : `creditcard.csv` n'est pas nécessaire pour lancer les tests.
Pour le régénérer : `python src/preparer_holdout.py` (nécessite `creditcard.csv`).

Les tests vérifient : l'état de l'API, le format de la réponse, la détection d'au moins 70 % des fraudes, un taux
de fausses alertes inférieur à 2 %, et la validation des entrées (colonne manquante, colonne en trop, liste vide,
valeur manquante, valeur non numérique).

## Intégration continue

À chaque `push` sur `main`, GitHub Actions exécute les tests puis construit l'image Docker et vérifie que le
conteneur répond.

## Surveillance de la dérive

```powershell
python src/monitoring.py
```

Compare des lots de paiements aux données d'entraînement avec le PSI (seuil 0,2) et le test de Kolmogorov-Smirnov,
et enregistre un tableau et un graphique dans `results/`. Sur un lot volontairement perturbé, les 5 variables
modifiées sont détectées, sans fausse détection parmi les 25 autres.

## Limites

- 21 fraudes sur 98 ne sont pas détectées (rappel de 0,786) ; le seuil de décision (0,5) n'est pas optimisé.
- Les variables `V1` à `V28` sont anonymisées : la dérive est simulée, non observée.
- L'image Docker est testée en CI mais n'est pas publiée dans un registre ni déployée.
