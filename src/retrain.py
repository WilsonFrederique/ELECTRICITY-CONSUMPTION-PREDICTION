"""
retrain.py — Boucle de retour du pipeline : réentraînement après détection de dérive

Ce que fait ce script :
1. Charge l'ancien modèle (model.pkl, entraîné sur 2024 uniquement)
2. Récupère les nouvelles données (2026 simulée avec dérive) et les ajoute aux anciennes
3. Réserve les 3 derniers mois (oct.-déc. 2026) comme jeu de TEST, que ni l'ancien
   ni le nouveau modèle n'ont vu : c'est la seule façon de les comparer équitablement
4. Entraîne DEUX candidats et les compare :
     - "tout_historique"  : 2024 + 2025 + jan.-sept. 2026
     - "nouveau_regime"   : uniquement les données depuis le début de la dérive
   Après une dérive, l'ancien passé peut contredire le présent : plus de données
   n'est pas forcément mieux. C'est ce que ce script permet de constater.
5. Enregistre chaque candidat dans MLflow, avec l'erreur de l'ancien modèle
6. PROMOTION : le meilleur candidat remplace model.pkl s'il bat l'ancien modèle
   (l'ancien est conservé dans model_v1.pkl, pour pouvoir revenir en arrière)

Usage : python src/retrain.py   (après generate_data.py et train.py)
"""

import os
import shutil
import sys

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from simulation import DEMAND_FACTOR, TEMPERATURE_SHIFT, TREND_START, simulate_2026

DATA_PATH = "data/consommation_electrique.csv"
NEW_DATA_PATH = "data/consommation_2026.csv"
MODEL_PATH = "model.pkl"
BACKUP_PATH = "model_v1.pkl"

# Mêmes variables et mêmes réglages que dans train.py : on compare deux
# versions du MÊME modèle, entraînées sur des données différentes.
FEATURES = ["heure", "jour_semaine", "mois", "est_weekend", "jour_ferie", "temperature"]
TARGET = "consommation_kwh"
HOLDOUT_START = "2026-10-01"
# Date à laquelle la dérive apparaît. Ici on la connaît car c'est une simulation ;
# dans un vrai projet, c'est le monitoring (Evidently) qui permet de la repérer.
DEBUT_NOUVEAU_REGIME = "2026-01-01"


def main() -> int:
    for path, cmd in [(DATA_PATH, "python src/generate_data.py"), (MODEL_PATH, "python src/train.py")]:
        if not os.path.exists(path):
            print(f"Fichier introuvable : {path}\n  -> génère-le avec : {cmd}")
            return 2

    old_model = joblib.load(MODEL_PATH)

    # --- 1) Données : anciennes + nouvelles ---
    anciennes = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
    nouvelles = simulate_2026(TEMPERATURE_SHIFT, DEMAND_FACTOR, TREND_START)
    nouvelles.to_csv(NEW_DATA_PATH, index=False)  # trace des nouvelles données (à versionner avec DVC)
    df = pd.concat([anciennes, nouvelles], ignore_index=True).sort_values("datetime")

    # --- 2) Découpage chronologique : le passé pour apprendre, le futur pour juger ---
    train = df[df["datetime"] < HOLDOUT_START]
    holdout = df[df["datetime"] >= HOLDOUT_START]
    print(f"Entraînement : {len(train)} lignes (2024 -> sept. 2026)")
    print(f"Test         : {len(holdout)} lignes (oct. -> déc. 2026)")

    # --- 3) Erreur de l'ANCIEN modèle sur ce test ---
    mae_old = mean_absolute_error(holdout[TARGET], old_model.predict(holdout[FEATURES]))

    # --- 4) Deux candidats, entraînés puis jugés sur le même test ---
    candidats = {
        "tout_historique": train,
        "nouveau_regime": train[train["datetime"] >= DEBUT_NOUVEAU_REGIME],
    }
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("prediction_consommation_electrique")

    resultats = {}
    for nom, donnees in candidats.items():
        with mlflow.start_run(run_name=f"retrain_{nom}"):
            modele = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
            modele.fit(donnees[FEATURES], donnees[TARGET])
            mae = mean_absolute_error(holdout[TARGET], modele.predict(holdout[FEATURES]))

            mlflow.log_param("model_type", "RandomForestRegressor")
            mlflow.log_param("strategie", nom)
            mlflow.log_param("train_rows", len(donnees))
            mlflow.log_param("holdout_start", HOLDOUT_START)
            mlflow.log_metric("mae_ancien_modele", mae_old)
            mlflow.log_metric("mae", mae)
            mlflow.sklearn.log_model(modele, "model", serialization_format="cloudpickle")
        resultats[nom] = (modele, mae, len(donnees))

    print("\n--- Comparaison sur le même test (oct.-déc. 2026) ---")
    print(f"  Ancien modèle (v1)                         : MAE = {mae_old:.3f} kWh")
    for nom, (_, mae, n) in resultats.items():
        print(f"  Candidat {nom:16s} ({n:5d} lignes) : MAE = {mae:.3f} kWh")

    # --- 5) Promotion : le meilleur candidat, seulement s'il bat l'ancien modèle ---
    meilleur = min(resultats, key=lambda nom: resultats[nom][1])
    new_model, mae_new, _ = resultats[meilleur]
    print(f"\n  Meilleur candidat : {meilleur} (amélioration de {(1 - mae_new / mae_old) * 100:.0f} % vs v1)")

    if mae_new < mae_old:
        shutil.copy(MODEL_PATH, BACKUP_PATH)
        joblib.dump(new_model, MODEL_PATH)
        print(f">>> v2 PROMU : {MODEL_PATH} remplacé (ancien conservé dans {BACKUP_PATH}).")
    else:
        print(">>> v2 REFUSÉ : pas meilleur que v1, on garde le modèle actuel.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
