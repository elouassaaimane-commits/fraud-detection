import pandas as pd
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)
df = pd.read_csv("data/test_paiements.csv")


def test_accueil():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["statut"] == "API en ligne"


def test_predict_format():
    X = df.drop(columns=["Class"]).head(5)
    r = client.post("/predict", json={"donnees": X.to_dict(orient="records")})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 5
    for p in preds:
        assert isinstance(p["fraude"], bool)
        assert 0.0 <= p["probabilite"] <= 1.0


def test_detecte_la_plupart_des_fraudes():
    fraudes = df[df["Class"] == 1].drop(columns=["Class"])
    r = client.post("/predict", json={"donnees": fraudes.to_dict(orient="records")})
    preds = r.json()["predictions"]
    taux = sum(p["fraude"] for p in preds) / len(preds)
    assert taux >= 0.7
