"""
simulation.py — Simulation des NOUVELLES données (année 2026) avec dérive.

Faute de vraies données de production, on simule ici ce que le système
recevrait en 2026 : un climat plus chaud et une demande plus forte.
Ce module est volontairement léger (numpy + pandas seulement) pour pouvoir
être utilisé partout : monitoring (monitor.py), réentraînement (retrain.py),
CI et image Docker.

Dans un vrai projet, ce module n'existerait pas : les nouvelles données
viendraient des compteurs, versionnées avec DVC.
"""

import numpy as np
import pandas as pd

TARGET = "consommation_kwh"  # colonne à prédire (même nom que dans generate_data.py)

# Scénario de dérive simulé (modifie ces valeurs pour tester d'autres scénarios)
TEMPERATURE_SHIFT = 3.0   # °C de plus qu'en 2024-2025 (climat plus chaud)
DEMAND_FACTOR = 1.15      # +15 % de consommation (nouveaux abonnés)
TREND_START = 2.5         # croissance naturelle déjà accumulée fin 2025 (voir generate_data.py).
                          # Le modèle n'a aucune variable "temps" : cette tendance est elle-même
                          # une dérive lente. Mettre 0.0 pour simuler une année "comme 2024".


def simulate_2026(temperature_shift: float, demand_factor: float,
                  trend_start: float = TREND_START) -> pd.DataFrame:
    """Simule l'année 2026 avec la même logique que generate_data.py + une dérive."""
    rng = np.random.default_rng(2026)  # seed différent de 2024-2025 : ce sont de NOUVELLES données

    df = pd.DataFrame({"datetime": pd.date_range("2026-01-01", "2026-12-31 23:00:00", freq="h")})
    df["heure"] = df["datetime"].dt.hour
    df["jour_semaine"] = df["datetime"].dt.day_of_week
    df["mois"] = df["datetime"].dt.month
    df["jour_annee"] = df["datetime"].dt.day_of_year
    df["est_weekend"] = df["jour_semaine"].isin([5, 6]).astype(int)

    feries = pd.to_datetime(["2026-01-01", "2026-03-29", "2026-05-01", "2026-06-26",
                             "2026-08-15", "2026-11-01", "2026-12-25"])
    df["jour_ferie"] = df["datetime"].dt.normalize().isin(feries).astype(int)

    # Température : même modèle qu'avant, mais décalée (DÉRIVE n°1 : climat plus chaud)
    cycle_annuel = 6 * np.sin(2 * np.pi * (df["jour_annee"] - 15) / 365.25)
    cycle_jour = 4 * np.sin(2 * np.pi * (df["heure"] - 9) / 24)
    df["temperature"] = (20 + temperature_shift + cycle_annuel + cycle_jour
                         + rng.normal(0, 1.5, len(df))).round(1)

    # Consommation : même physique qu'avant, avec la tendance qui se poursuit
    profil = (3 * np.exp(-((df["heure"] - 7) ** 2) / (2 * 2 ** 2))
              + 5 * np.exp(-((df["heure"] - 19) ** 2) / (2 * 2.5 ** 2)))
    conso = (8 + profil
             + np.where(df["est_weekend"] == 1, -0.8, 0)
             + 0.08 * (df["temperature"] - 22) ** 2
             + np.where(df["jour_ferie"] == 1, -1.2, 0)
             + trend_start + np.linspace(0, 1.25, len(df))   # la tendance continue après 2025
             + rng.normal(0, 0.6, len(df)))
    # DÉRIVE n°2 : demande plus forte (nouveaux abonnés)
    df[TARGET] = (conso * demand_factor).clip(lower=0.5).round(2)
    return df
