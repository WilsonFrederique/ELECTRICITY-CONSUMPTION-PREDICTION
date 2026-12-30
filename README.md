# Electricity Consumption Prediction

A complete MLOps pipeline for hourly electricity consumption forecasting: data generation, model training and tracking, HTTP API serving, drift detection, and automated retraining.

The project is designed to run end to end locally, in continuous integration (GitHub Actions), or inside a Docker container.

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [API](#api)
- [Docker](#docker)
- [Tests and Continuous Integration](#tests-and-continuous-integration)
- [Monitoring and Retraining](#monitoring-and-retraining)

## Overview

The project predicts electricity consumption (in kWh) from calendar and weather-related features:

| Feature | Description |
| --- | --- |
| `heure` | Hour of the day (0–23) |
| `jour_semaine` | Day of the week (0 = Monday … 6 = Sunday) |
| `mois` | Month (1–12) |
| `est_weekend` | 1 if the day is a weekend, otherwise 0 |
| `jour_ferie` | 1 if the day is a public holiday, otherwise 0 |
| `temperature` | Temperature in °C |

The model is trained on a simulated hourly dataset spanning two years (2024–2025), using a chronological split: 2024 for training and 2025 for evaluation.

## Pipeline Architecture

1. **Data generation** (`src/generate_data.py`) — produces a reproducible hourly dataset (fixed seed) with consumption profiles, seasonality, public holidays, and temperature.
2. **Training** (`src/train.py`) — compares a linear regression (with feature engineering) and a Random Forest, logs parameters, metrics, and models to MLflow, then saves the best model to `model.pkl`.
3. **Serving** (`src/main.py`) — exposes the model through a FastAPI application with Pydantic validation and automatically generated OpenAPI documentation.
4. **Monitoring** (`src/monitor.py`) — compares reference data with a simulated 2026 year showing drift and generates an Evidently report (`reports/drift_report.html`).
5. **Retraining** (`src/retrain.py`) — evaluates two training strategies on a shared holdout set; if a candidate improves on the production model, it is promoted to `model.pkl` (the previous model is preserved as `model_v1.pkl`).
6. **Simulation** (`src/simulation.py`) — generates the new 2026 data with climate drift and increased demand.

## Project Structure

```text
.
├── .github/workflows/ci.yml   # CI pipeline: data generation, training, tests, Docker build
├── data/                      # Generated data (not versioned)
├── notebooks/                 # Data generation notebook
├── reports/                   # Evidently drift reports (not versioned)
├── src/
│   ├── generate_data.py       # 2024–2025 dataset generation
│   ├── train.py               # Training, evaluation, and MLflow tracking
│   ├── main.py                # FastAPI application
│   ├── monitor.py             # Drift detection with Evidently
│   ├── retrain.py             # Retraining and model promotion
│   ├── simulation.py          # 2026 new data simulation
│   └── test_main.py           # Automated API tests
├── Dockerfile
├── dockerignore
├── requirements.txt
└── requirements-docker.txt
```

## Prerequisites

- Python 3.11
- Docker (optional, for containerization)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the full pipeline in order:

```bash
# 1. Generate the 2024–2025 data
python src/generate_data.py

# 2. Train the model and log metrics to MLflow
python src/train.py

# 3. Start the prediction API
uvicorn src.main:app --reload
```

Optional monitoring and retraining steps:

```bash
# Generate the Evidently drift report
python src/monitor.py

# Retrain and promote a candidate model if it performs better
python src/retrain.py
```

Generated data (`data/`), models (`*.pkl`), the MLflow database (`mlflow.db`), and reports (`reports/`) are excluded from Git and recreated by the scripts.

## API

Once the server is running, interactive documentation is available at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | API health check |
| `POST` | `/predict` | Predict hourly consumption in kWh |

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "heure": 19,
    "jour_semaine": 2,
    "mois": 7,
    "est_weekend": 0,
    "jour_ferie": 0,
    "temperature": 15.5
  }'
```

Response:

```json
{
  "consommation_predite_kwh": 21.28
}
```

Invalid requests (missing fields, out-of-range values) return a detailed `422` error from FastAPI.

## Docker

Build and run the image:

```bash
docker build -t electricity-api .
docker run -p 8000:8000 electricity-api
```

The build runs data generation, initial training, and retraining in sequence so that the image contains a ready-to-serve model. The port can be configured through the `PORT` environment variable (defaults to 8000):

```bash
docker run -e PORT=8080 -p 8080:8080 electricity-api
```

## Tests and Continuous Integration

```bash
python -m pytest src/test_main.py -v
```

The GitHub Actions workflow `.github/workflows/ci.yml` runs on every push or pull request to `main`:

1. dependency installation;
2. data generation;
3. model training and retraining;
4. API test execution;
5. Docker image build.

## Monitoring and Retraining

- **MLflow** tracks experiments in `mlflow.db` (SQLite database): parameters, metrics (MAE, RMSE, R²), variable coefficients or feature importances, and trained models.
- **Evidently** generates an HTML drift report comparing training data with the simulated 2026 data, and compares the current model error against the reference error.
- **Retraining**: `src/retrain.py` compares the “full history” and “new regime” strategies on the last three months of 2026. The best candidate replaces the deployed model only if it performs better, while preserving the previous version.
