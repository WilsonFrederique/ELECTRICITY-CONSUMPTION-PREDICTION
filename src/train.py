"""
train.py — Étape 1/2 du pipeline : Entraînement + Code

Ce script :
1. Charge les données simulées (consommation_electrique.csv)
2. Prépare les features (X) et la cible (y)
3. Découpe train/test de façon CHRONOLOGIQUE (pas aléatoire, car série temporelle)
4. Entraîne une régression linéaire
5. Évalue le modèle (MAE, RMSE, R²)
6. Log tout dans MLflow (paramètres, métriques, modèle)
7. Sauvegarde le modèle en .pkl pour l'étape FastAPI

Usage : python src/train.py
"""

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
# 1. Chargement des données
# ---------------------------------------------------------------------------
DATA_PATH = "data/consommation_electrique.csv"
MODEL_OUTPUT_PATH = "model.pkl"

df = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

print(f"Données chargées : {df.shape[0]} lignes")

# ---------------------------------------------------------------------------
# 2. Préparation des features (X) et de la cible (y)
# ---------------------------------------------------------------------------
TARGET = "consommation_kwh"

# --- Feature engineering pour aider un modèle LINÉAIRE à capter les patterns
# non-linéaires qu'on a simulés (voir explication dans le chat) ---

# 1) Encodage cyclique de l'heure : sin/cos pour que 23h et 0h soient "proches"
#    aux yeux du modèle (un simple entier 0-23 ne le permet pas).
df["heure_sin"] = np.sin(2 * np.pi * df["heure"] / 24)
df["heure_cos"] = np.cos(2 * np.pi * df["heure"] / 24)

# 2) Écart quadratique à la température de confort (22°C) : transforme la
#    relation en "U" en une relation linéaire avec cette nouvelle feature.
df["ecart_temp_confort"] = (df["temperature"] - 22) ** 2

# Deux jeux de features : un pour le modèle linéaire (avec feature engineering),
# un pour le Random Forest (features brutes, il gère la non-linéarité seul).
FEATURES_LINEAR = [
    "heure_sin", "heure_cos", "jour_semaine", "mois",
    "est_weekend", "jour_ferie", "ecart_temp_confort",
]
FEATURES_RF = ["heure", "jour_semaine", "mois", "est_weekend", "jour_ferie", "temperature"]

y = df[TARGET]

# ---------------------------------------------------------------------------
# 3. Split chronologique train/test
# ---------------------------------------------------------------------------
# IMPORTANT : pas de train_test_split classique (qui mélange au hasard) car on
# travaille sur une série temporelle. On entraîne sur le passé, on teste sur le futur.
# Ici : 2024 = train, 2025 = test.
split_date = "2025-01-01"
train_mask = df["datetime"] < split_date
test_mask = df["datetime"] >= split_date

y_train, y_test = y[train_mask], y[test_mask]
print(f"Train (2024) : {train_mask.sum()} lignes | Test (2025) : {test_mask.sum()} lignes")

# ---------------------------------------------------------------------------
# 4. Entraînement + 5. Évaluation + 6. Tracking MLflow
# ---------------------------------------------------------------------------
# On force explicitement le dossier de stockage local (./mlruns) plutôt que de
# laisser MLflow deviner un emplacement par défaut : sur Windows, si le nom de
# ton compte utilisateur contient un espace (ex: "HP OMEN"), la résolution par
# défaut de MLflow plante à cause d'un bug d'encodage d'URL (%20).
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("prediction_consommation_electrique")


def train_and_log(run_name, model, features, is_linear):
    """Entraîne un modèle, évalue, et log tout dans MLflow. Retourne (model, r2)."""
    X_train = df.loc[train_mask, features]
    X_test = df.loc[test_mask, features]

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_param("features", features)
        mlflow.log_param("split_date", split_date)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"\n--- {run_name} ---")
        print(f"MAE  : {mae:.3f} kWh | RMSE : {rmse:.3f} kWh | R² : {r2:.3f}")

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        if is_linear:
            print("Coefficients :")
            for feature, coef in zip(features, model.coef_):
                print(f"  {feature:20s} : {coef:+.4f}")
                mlflow.log_metric(f"coef_{feature}", coef)
        else:
            print("Importance des features :")
            for feature, imp in sorted(
                zip(features, model.feature_importances_), key=lambda t: -t[1]
            ):
                print(f"  {feature:20s} : {imp:.4f}")

        mlflow.sklearn.log_model(model, "model", serialization_format="cloudpickle")
        return model, r2


# --- Modèle 1 : régression linéaire + feature engineering ---
model_linear, r2_linear = train_and_log(
    "linear_regression_feature_engineered",
    LinearRegression(),
    FEATURES_LINEAR,
    is_linear=True,
)

# --- Modèle 2 : Random Forest sur features brutes ---
model_rf, r2_rf = train_and_log(
    "random_forest_baseline",
    RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
    FEATURES_RF,
    is_linear=False,
)

# ---------------------------------------------------------------------------
# 7. On garde le meilleur des deux comme model.pkl (pour l'étape FastAPI)
# ---------------------------------------------------------------------------
print(f"\n=== Comparaison finale : Linéaire R²={r2_linear:.3f} | Random Forest R²={r2_rf:.3f} ===")

best_model, best_name = (
    (model_rf, "RandomForestRegressor") if r2_rf > r2_linear else (model_linear, "LinearRegression")
)
joblib.dump(best_model, MODEL_OUTPUT_PATH)
print(f"Meilleur modèle ({best_name}) sauvegardé : {MODEL_OUTPUT_PATH}")
