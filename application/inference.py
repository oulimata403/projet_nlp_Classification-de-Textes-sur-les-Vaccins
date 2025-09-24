# inference.py
import joblib
from pathlib import Path
from typing import List, Dict

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "modele" / "model.joblib"

# Chargement du modèle baseline
print("Chargement du modèle joblib...")

try:
    model = joblib.load(MODEL_PATH)
    print("Modèle baseline chargé avec succès !")
except Exception as e:
    print(f"Erreur lors du chargement du modèle: {e}")
    model = None

# Labels utilisés : -1 (Négatif), 0 (Neutre), 1 (Positif)
id2label: Dict[int, str] = {
    -1: "Négatif",
     0: "Neutre",
     1: "Positif"
}

def predict(texts: List[str]) -> Dict[str, List]:
    """
    Prend une liste de textes et retourne les prédictions du modèle baseline.
    """
    if model is None:
        raise RuntimeError("Le modèle n'est pas disponible.")

    preds = model.predict(texts).tolist()
    # Probabilités associées aux classes
    probs = model.predict_proba(texts).tolist()
    labels = [id2label.get(p, "Inconnu") for p in preds]

    return {
        "labels": labels,
        "predictions": preds,
        "probabilities": probs,
        "sentiment_classes": id2label
    }
