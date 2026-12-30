---
title: Electricity Consumption Model
emoji: ⚡
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Prédiction de consommation électrique (contexte JIRAMA, Madagascar)

Modèle qui prédit la consommation électrique horaire (en kWh) à partir de l'heure, du jour,
du mois, des jours fériés et de la température.

> Les données sont **simulées** : ce projet démontre un pipeline MLOps complet, pas une
> performance mesurée sur de vraies données.

## Deux déploiements du même modèle

- **Render** : API FastAPI empaquetée dans une image Docker (`GET /`, `POST /predict`, `GET /docs`).
- **Hugging Face Spaces** : démo web Gradio (`app.py`). Le SDK Docker de Spaces étant payant,
  on utilise ici le SDK Gradio, gratuit. Au premier démarrage, l'application fabrique elle-même
  les données et le modèle (environ 30 secondes).

Exemple de requête pour l'API :

```json
{
  "heure": 19,
  "jour_semaine": 2,
  "mois": 1,
  "est_weekend": 0,
  "jour_ferie": 0,
  "temperature": 28.0
}
```

(`jour_semaine` : 0 = lundi ... 6 = dimanche, donc 2 = mercredi.)

## Le pipeline

DVC + scikit-learn + MLflow (entraînement) → FastAPI (API) → GitHub Actions (CI/CD)
→ Docker (build) → Render et Hugging Face Spaces (déploiement) → Evidently AI (monitoring,
avec réentraînement en cas de dérive).

## Lancer en local

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
python src/retrain.py

uvicorn src.main:app --reload          # l'API FastAPI
pip install gradio && python app.py    # ou la démo Gradio
```