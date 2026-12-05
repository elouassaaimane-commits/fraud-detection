import streamlit as st
import pandas as pd
import requests

st.title("🔍 Détection de fraude bancaire")
st.write("Charge un fichier CSV de paiements, le modèle indique les paiements suspects.")

fichier = st.file_uploader("Fichier CSV", type="csv")

if fichier:
    df = pd.read_csv(fichier)
    if "Class" in df.columns:
        df = df.drop(columns=["Class"])
    df = df.head(500)

    if st.button("Analyser"):
        rep = requests.post(
            "http://localhost:8000/predict",
            json={"donnees": df.to_dict(orient="records")},
        ).json()["predictions"]

        df["Résultat"] = ["🚨 Fraude" if r["fraude"] else "✅ Normal" for r in rep]
        df["Probabilité"] = [r["probabilite"] for r in rep]

        st.metric("Paiements analysés", len(df))
        st.metric("Fraudes détectées", int((df["Résultat"] == "🚨 Fraude").sum()))
        st.dataframe(df.sort_values("Probabilité", ascending=False))