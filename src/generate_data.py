"""
generate_data.py — Génère le dataset simulé de consommation électrique.

Reprend exactement la logique du notebook 01_generation_donnees.ipynb, sous
forme de script exécutable — utile pour régénérer les données de façon
identique (seed fixé) en local ou dans un pipeline CI/CD, sans dépendre de
Colab ni d'un notebook.

Usage : python src/generate_data.py
"""

import os

import numpy as np
import pandas as pd

np.random.seed(42)

OUTPUT_PATH = "data/consommation_electrique.csv"

# --- 1. Axe temporel : 2 ans, granularité horaire ---
date_range = pd.date_range(start="2024-01-01", end="2025-12-31 23:00:00", freq="h")
df = pd.DataFrame({"datetime": date_range})

# --- 2. Variables calendaires ---
df["heure"] = df["datetime"].dt.hour
df["jour_semaine"] = df["datetime"].dt.day_of_week
df["mois"] = df["datetime"].dt.month
df["jour_annee"] = df["datetime"].dt.day_of_year
df["est_weekend"] = df["jour_semaine"].isin([5, 6]).astype(int)

jours_feries = pd.to_datetime([
    "2024-01-01", "2024-03-29", "2024-05-01", "2024-06-26", "2024-08-15", "2024-11-01", "2024-12-25",
    "2025-01-01", "2025-03-29", "2025-05-01", "2025-06-26", "2025-08-15", "2025-11-01", "2025-12-25",
])
df["jour_ferie"] = df["datetime"].dt.normalize().isin(jours_feries).astype(int)

# --- 3. Température simulée ---
cycle_annuel = 6 * np.sin(2 * np.pi * (df["jour_annee"] - 15) / 365.25)
cycle_journalier = 4 * np.sin(2 * np.pi * (df["heure"] - 9) / 24)
bruit_temp = np.random.normal(0, 1.5, len(df))
df["temperature"] = (20 + cycle_annuel + cycle_journalier + bruit_temp).round(1)

# --- 4. Consommation simulée (cible) ---
profil_horaire = (
    3 * np.exp(-((df["heure"] - 7) ** 2) / (2 * 2 ** 2))
    + 5 * np.exp(-((df["heure"] - 19) ** 2) / (2 * 2.5 ** 2))
)
effet_weekend = np.where(df["est_weekend"] == 1, -0.8, 0)
effet_temperature = 0.08 * (df["temperature"] - 22) ** 2
effet_ferie = np.where(df["jour_ferie"] == 1, -1.2, 0)
tendance = np.linspace(0, 2.5, len(df))
bruit = np.random.normal(0, 0.6, len(df))

df["consommation_kwh"] = (
    8 + profil_horaire + effet_weekend + effet_temperature + effet_ferie + tendance + bruit
).clip(lower=0.5).round(2)

# --- 5. Sauvegarde ---
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f"Données générées : {df.shape[0]} lignes -> {OUTPUT_PATH}")
