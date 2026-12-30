"""
main.py — Étape 2/6 du pipeline : Code (API)

Ce script expose model.pkl via une API HTTP, pour que d'autres programmes
puissent demander une prédiction de consommation électrique.

Lancement local : uvicorn src.main:app --reload
Documentation interactive générée automatiquement : http://127.0.0.1:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Chargement du modèle entraîné (une seule fois, au démarrage de l'API —
# pas à chaque requête, ce serait beaucoup trop lent).
# ---------------------------------------------------------------------------
MODEL_PATH = "model.pkl"
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="API de prédiction de consommation électrique",
    description="Prédit la consommation électrique (kWh) à partir de conditions données.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Schéma des données attendues en entrée (Pydantic).
# FastAPI valide automatiquement chaque requête contre ce schéma AVANT
# d'exécuter le code de la route : si un champ manque ou a le mauvais type,
# l'utilisateur reçoit une erreur claire, sans qu'on ait à écrire ces
# vérifications nous-mêmes.
# ---------------------------------------------------------------------------
class PredictionInput(BaseModel):
    heure: int = Field(..., ge=0, le=23, description="Heure de la journée (0-23)")
    jour_semaine: int = Field(..., ge=0, le=6, description="0=Lundi ... 6=Dimanche")
    mois: int = Field(..., ge=1, le=12, description="Mois (1-12)")
    est_weekend: int = Field(..., ge=0, le=1, description="1 si weekend, sinon 0")
    jour_ferie: int = Field(..., ge=0, le=1, description="1 si jour férié, sinon 0")
    temperature: float = Field(..., description="Température en °C")

    # Exemple affiché automatiquement dans la doc interactive (/docs)
    class Config:
        json_schema_extra = {
            "example": {
                "heure": 19,
                "jour_semaine": 2,
                "mois": 7,
                "est_weekend": 0,
                "jour_ferie": 0,
                "temperature": 15.5,
            }
        }


class PredictionOutput(BaseModel):
    consommation_predite_kwh: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    """Route de base, utile pour vérifier rapidement que l'API tourne."""
    return {"message": "API de prédiction de consommation électrique — voir /docs"}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    """Reçoit des conditions (heure, météo...) et renvoie une prédiction de consommation."""
    # On respecte STRICTEMENT le même ordre ET les mêmes noms de colonnes que
    # lors de l'entraînement (FEATURES_RF dans train.py), via un DataFrame —
    # sinon le modèle interprète les colonnes à l'envers ou émet un warning.
    features = pd.DataFrame([{
        "heure": data.heure,
        "jour_semaine": data.jour_semaine,
        "mois": data.mois,
        "est_weekend": data.est_weekend,
        "jour_ferie": data.jour_ferie,
        "temperature": data.temperature,
    }])

    prediction = model.predict(features)[0]

    return PredictionOutput(consommation_predite_kwh=round(float(prediction), 2))
