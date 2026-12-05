from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="API Détection de Fraude")
model = joblib.load("models/model_rf.joblib")

class Paiements(BaseModel):
    donnees: list[dict]

@app.get("/")
def accueil():
    return {"statut": "API en ligne"}

@app.post("/predict")
def predict(p: Paiements):
    X = pd.DataFrame(p.donnees)
    proba = model.predict_proba(X)[:, 1]
    return {
        "predictions": [
            {"fraude": bool(x >= 0.5), "probabilite": round(float(x), 4)}
            for x in proba
        ]
    }