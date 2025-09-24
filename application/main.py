# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
from application.inference import predict, model, id2label


# --- API FastAPI ---
app = FastAPI(
    title="API NLP - Sentiment Vaccins (Baseline)",
    description="Prédiction 3 classes : -1 Négatif, 0 Neutre, 1 Positif",
    version="1.0"
)

# --- Schéma d'entrée ---
class TextIn(BaseModel):
    texts: List[str]

# --- Schéma de sortie ---
class PredictionOut(BaseModel):
    labels: List[str]
    predictions: List[int]
    probabilities: List[List[float]]
    sentiment_classes: Dict[int, str]

# --- Routes ---
@app.get("/")
async def root():
    return {"message": "API NLP - Baseline TF-IDF + Régression Logistique"}

@app.get("/health")
async def health():
    return {
        "status": "ok" if model is not None else "error",
        "model_loaded": model is not None
    }

@app.post("/predict", response_model=PredictionOut)
async def make_prediction(payload: TextIn):
    try:
        result = predict(payload.texts)
        return result
    except Exception as e:
        return {
            "labels": ["error"] * len(payload.texts),
            "predictions": [-1] * len(payload.texts),
            "probabilities": [[1.0, 0.0, 0.0]] * len(payload.texts),
            "sentiment_classes": id2label,
            "error": str(e)
        }
