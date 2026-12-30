"""
monitor.py — Étape 6/6 du pipeline : Monitor (Evidently AI)

Ce script surveille si le modèle déployé est encore adapté aux données qu'il reçoit :
1. Référence = les données d'entraînement (2024)
2. Données courantes = une année 2026 SIMULÉE avec une dérive volontaire
   (climat plus chaud + demande plus forte), faute de vraies données de production
3. Evidently compare les deux, colonne par colonne, et produit un rapport HTML
4. On mesure aussi l'erreur réelle du modèle sur les données courantes
5. Si la dérive est trop forte -> recommandation de réentraîner (retour à l'étape 1)

Usage : python src/monitor.py
Résultat : reports/drift_report.html (à ouvrir dans le navigateur)
"""

import os
import sys

import joblib
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import mean_absolute_error

from simulation import DEMAND_FACTOR, TEMPERATURE_SHIFT, TREND_START, simulate_2026

DATA_PATH = "data/consommation_electrique.csv"
MODEL_PATH = "model.pkl"
REPORT_PATH = "reports/drift_report.html"

# Les 6 colonnes que l'API reçoit réellement (FEATURES_RF dans train.py)
FEATURES = ["heure", "jour_semaine", "mois", "est_weekend", "jour_ferie", "temperature"]
TARGET = "consommation_kwh"

# Seuil de décision : au-delà, on recommande de réentraîner le modèle
MAE_DEGRADATION_LIMIT = 1.5  # le MAE courant ne doit pas dépasser 1,5x le MAE de référence


def verifier_fichiers() -> bool:
    """Vérifie que les données et le modèle existent, avec un message d'aide sinon."""
    manquants = [(path, cmd) for path, cmd in [
        (DATA_PATH, "python src/generate_data.py"),
        (MODEL_PATH, "python src/train.py"),
    ] if not os.path.exists(path)]
    for path, cmd in manquants:
        print(f"Fichier introuvable : {path}\n  -> génère-le avec : {cmd}")
    if manquants:
        print("(Ces fichiers ne sont pas dans Git : ils sont recréés à chaque nouveau clone.)")
    return not manquants


def main() -> int:
    if not verifier_fichiers():
        return 2
    # --- Référence : les données sur lesquelles le modèle a été entraîné (2024) ---
    full = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
    reference = full[full["datetime"] < "2025-01-01"].copy()

    # --- Données courantes : 2026 simulée avec dérive ---
    current = simulate_2026(TEMPERATURE_SHIFT, DEMAND_FACTOR, TREND_START)

    # --- Prédictions du modèle déployé sur les deux jeux ---
    model = joblib.load(MODEL_PATH)
    reference["prediction"] = model.predict(reference[FEATURES])
    current["prediction"] = model.predict(current[FEATURES])

    # --- Rapport Evidently : dérive des 6 features + de la cible + des prédictions ---
    columns = FEATURES + [TARGET, "prediction"]
    report = Report([DataDriftPreset(columns=columns)])
    snapshot = report.run(current[columns], reference[columns])

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    snapshot.save_html(REPORT_PATH)
    print(f"Rapport Evidently sauvegardé : {REPORT_PATH}")

    # --- Résumé lisible, lu directement dans le résultat d'Evidently ---
    # Evidently mesure une "distance" entre la distribution de référence et la
    # courante (Wasserstein pour les nombres continus, Jensen-Shannon pour les
    # catégories). Au-dessus du seuil (0.1 par défaut), la colonne a dérivé.
    print("\n--- Dérive par colonne (selon Evidently) ---")
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if not config["type"].endswith("ValueDrift"):
            continue
        distance, seuil = metric["value"], config["threshold"]
        etat = "DÉRIVE" if distance > seuil else "stable"
        print(f"  {config['column']:20s} distance = {distance:.4f} (seuil {seuil})  -> {etat}")

    # --- Performance réelle du modèle (possible ici car on connaît la vraie conso) ---
    # Baseline équitable : 2025 = jeu de test, jamais vu à l'entraînement.
    # (Mesurer sur 2024 serait trop flatteur : le modèle l'a déjà appris par coeur.)
    holdout = full[full["datetime"] >= "2025-01-01"].copy()
    holdout["prediction"] = model.predict(holdout[FEATURES])
    mae_ref = mean_absolute_error(holdout[TARGET], holdout["prediction"])
    mae_cur = mean_absolute_error(current[TARGET], current["prediction"])
    ratio = mae_cur / mae_ref
    print("\n--- Erreur du modèle ---")
    print(f"  MAE référence (2025, test) : {mae_ref:.3f} kWh")
    print(f"  MAE courante  (2026) : {mae_cur:.3f} kWh  (x{ratio:.2f})")

    # --- Décision : boucle de retour vers l'étape 1 ---
    if ratio > MAE_DEGRADATION_LIMIT:
        print("\n>>> RÉENTRAÎNEMENT RECOMMANDÉ : le modèle s'est nettement dégradé.")
        return 1
    print("\n>>> Modèle toujours acceptable.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
