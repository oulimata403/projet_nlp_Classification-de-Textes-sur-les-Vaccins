# app.py
import streamlit as st
import requests
import pandas as pd
import time
from typing import List, Tuple

st.set_page_config(page_title="NLP Sentiment - Vaccins", layout="wide")

# ---------------------------
# Titre et description
# ---------------------------
st.title("📡 Interface Web — Classification de sentiment (Vaccins)")

st.markdown(
    """
    Ce frontend envoie des textes à votre API FastAPI (déployée sur Cloud Run ou local)
    et reçoit les labels et probabilités (3 classes : -1 Négatif, 0 Neutre, 1 Positif).
    """
)

# ---------------------------
# Sidebar: configuration API
# ---------------------------
st.sidebar.header("Configuration")
DEFAULT_API = "https://fastapi-nlp-service-919952609916.europe-west1.run.app"
api_url = st.sidebar.text_input("API base URL (sans slash final)", value=DEFAULT_API)
if api_url.endswith("/"):
    api_url = api_url[:-1]

predict_endpoint = f"{api_url}/predict"
health_endpoint = f"{api_url}/health"

st.sidebar.write("Endpoints:")
st.sidebar.code(predict_endpoint)
st.sidebar.code(health_endpoint)

# Vérification de l'API
if st.sidebar.button("Vérifier API /health"):
    try:
        r = requests.get(health_endpoint, timeout=10)
        st.sidebar.success(f"Réponse : {r.status_code} — {r.json()}")
    except Exception as e:
        st.sidebar.error(f"Erreur de connexion: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("⚙️ Options")
batch_size = st.sidebar.number_input("Batch size (requests)", min_value=1, max_value=64, value=16)

# ---------------------------
# Input: single or multiple texts
# ---------------------------
mode = st.radio("Mode de saisie", ("Texte unique", "Plusieurs textes (ligne par ligne)"))

if mode == "Texte unique":
    text = st.text_area("Entrez un texte à analyser", height=160)
    texts_list = [text.strip()] if text and text.strip() else []
else:
    texts_blob = st.text_area("Entrez plusieurs textes (une phrase par ligne)", height=240)
    texts_list = [t.strip() for t in texts_blob.splitlines() if t.strip()]

# ---------------------------
# Presets exemples
# ---------------------------
st.markdown("### Exemples rapides")
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("Exemple 1"):
        texts_list = ["Le vaccin COVID est très efficace"]
with c2:
    if st.button("Exemple 2"):
        texts_list = ["Je suis inquiet à propos des effets secondaires", "La vaccination est essentielle"]
with c3:
    if st.button("Exemple 3"):
        texts_list = [
            "Les bénéfices du vaccin dépassent les risques",
            "Je n'ai pas confiance dans ce vaccin",
            "Il faudrait plus d'études"
        ]

# ---------------------------
# Helper: call API
# ---------------------------
def call_predict_api(texts: List[str], endpoint: str, timeout: int = 30) -> Tuple[List[str], List[List[float]], List[int]]:
    """
    Appelle POST /predict { "texts": [...] } et renvoie (labels, probabilities, preds)
    """
    payload = {"texts": texts}
    headers = {"Content-Type": "application/json"}
    resp = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    labels = data.get("labels") or []
    probs = data.get("probabilities") or []
    preds = data.get("predictions") or []
    return labels, probs, preds

# ---------------------------
# Bouton: Envoyer à l'API
# ---------------------------
if st.button("📤 Envoyer à l'API" if texts_list else "📤 Entrez au moins un texte"):
    if not texts_list:
        st.warning("Veuillez entrer au moins un texte.")
    else:
        with st.spinner("Envoi à l'API et récupération des prédictions..."):
            try:
                all_labels = []
                all_probs = []
                all_preds = []

                for i in range(0, len(texts_list), batch_size):
                    batch = texts_list[i:i + batch_size]
                    labels, probs, preds = call_predict_api(batch, predict_endpoint, timeout=120)
                    all_labels.extend(labels)
                    all_probs.extend(probs)
                    all_preds.extend(preds)
                    time.sleep(0.1)

                rows = []
                for t, lab, p, pr in zip(texts_list, all_labels, all_probs, all_preds):
                    p_norm = p if isinstance(p, list) else list(p)
                    rows.append({
                        "text": t,
                        "label": lab,
                        "pred_int": int(pr),
                        "p_neg": float(p_norm[0]) if len(p_norm) > 0 else 0.0,
                        "p_neu": float(p_norm[1]) if len(p_norm) > 1 else 0.0,
                        "p_pos": float(p_norm[2]) if len(p_norm) > 2 else 0.0
                    })

                df = pd.DataFrame(rows)

                st.success("✅ Prédictions reçues")
                st.subheader("Résultats")
                st.dataframe(df[["text", "label", "pred_int", "p_neg", "p_neu", "p_pos"]].rename(
                    columns={
                        "pred_int": "prediction (int)",
                        "p_neg": "prob_negatif",
                        "p_neu": "prob_neutre",
                        "p_pos": "prob_positif"
                    }), use_container_width=True)

                # Télécharger CSV
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button("📥 Télécharger CSV", data=csv, file_name="predictions.csv", mime="text/csv")

                # Graphiques bar
                st.subheader("Visualisation (probabilités par texte)")
                for idx, row in df.iterrows():
                    cols = st.columns([6, 3])
                    with cols[0]:
                        st.write(f"**Texte {idx+1}**: {row['text']}")
                        st.caption(f"Label: {row['label']} — prédiction int: {row['pred_int']}")
                    with cols[1]:
                        st.bar_chart(pd.DataFrame({
                            "p": [row["p_neg"], row["p_neu"], row["p_pos"]]
                        }, index=["Négatif", "Neutre", "Positif"]))
            except requests.exceptions.HTTPError as he:
                st.error(f"Erreur HTTP: {he.response.status_code} — {he.response.text}")
            except Exception as e:
                st.error(f"Erreur lors de l'appel à l'API: {e}")
else:
    st.info("Entrez un texte (ou plusieurs, une phrase par ligne) puis cliquez sur 'Envoyer à l'API'.")

