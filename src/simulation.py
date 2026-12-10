import time
import pandas as pd
import requests
import streamlit as st

URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Simulation temps réel", layout="wide")
st.title("🔴 Simulation en temps réel – Détection de fraude")

df = pd.read_csv("data/simulation.csv")
vrai = df["Class"].tolist()
X = df.drop(columns=["Class"])

vitesse = st.sidebar.slider("Délai entre deux paiements (s)", 0.1, 2.0, 0.5, 0.1)
lancer = st.sidebar.button("▶️ Démarrer la simulation")

zone_alerte = st.empty()
c1, c2, c3, c4 = st.columns(4)
m_total, m_alertes, m_bonnes, m_ratees = c1.empty(), c2.empty(), c3.empty(), c4.empty()
st.subheader("Probabilité de fraude (en direct)")
zone_graph = st.empty()
st.subheader("Derniers paiements")
zone_table = st.empty()

if lancer:
    historique = []
    total = alertes = bonnes = ratees = 0
    for i in range(len(X)):
        ligne = X.iloc[[i]]
        rep = requests.post(
            URL, json={"donnees": ligne.to_dict(orient="records")}, timeout=30
        ).json()["predictions"][0]
        fraude, proba, reel = rep["fraude"], rep["probabilite"], vrai[i]
        montant = float(ligne["Amount"].iloc[0])

        total += 1
        alertes += int(fraude)
        bonnes += int(fraude and reel == 1)
        ratees += int((not fraude) and reel == 1)

        if fraude:
            zone_alerte.error(
                f"🚨 FRAUDE détectée – paiement n°{total} – {montant:.2f} – probabilité {proba:.2f}"
            )
        else:
            zone_alerte.success(f"✅ Paiement n°{total} normal – {montant:.2f} – probabilité {proba:.2f}")

        m_total.metric("Paiements analysés", total)
        m_alertes.metric("Alertes fraude", alertes)
        m_bonnes.metric("Fraudes détectées", bonnes)
        m_ratees.metric("Fraudes manquées", ratees)

        historique.append(
            {
                "N°": total,
                "Montant": round(montant, 2),
                "Réel": "Fraude" if reel == 1 else "Normal",
                "Prédit": "Fraude" if fraude else "Normal",
                "Probabilité": proba,
            }
        )
        h = pd.DataFrame(historique)
        zone_graph.line_chart(h.set_index("N°")["Probabilité"])
        zone_table.dataframe(h.tail(10).iloc[::-1], hide_index=True, width="stretch")
        time.sleep(vitesse)

    st.success("Simulation terminée ✅")