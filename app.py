"""
app.py — Démo Gradio pour Hugging Face Spaces

Le SDK Docker de Hugging Face Spaces est proposé en option payante. Le SDK Gradio,
lui, est gratuit : au lieu de construire notre Dockerfile, Hugging Face lance
simplement ce fichier. L'API FastAPI + Docker reste déployée sur Render ; ici on
propose une interface web de démonstration qui utilise le MÊME modèle.

Contrainte du palier gratuit : les Spaces Gradio gratuits tournent sur du matériel
"ZeroGPU", qui exige qu'au moins une fonction soit marquée @spaces.GPU. Notre modèle
(un Random Forest) n'a pas besoin de GPU : le marquage ne sert qu'à satisfaire cette
règle. Hors de Hugging Face (en local), il est simplement ignoré.

Lancement local : python app.py
"""

import os
import subprocess
import sys

try:
    import spaces  # présent automatiquement sur Hugging Face Spaces

    gpu = spaces.GPU
except ImportError:  # en local : décorateur sans effet, utilisable avec ou sans arguments

    def gpu(func=None, **_options):
        return func if func is not None else (lambda f: f)


import gradio as gr
import joblib
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on génère seulement des images
import matplotlib.pyplot as plt
import pandas as pd

MODEL_PATH = "model.pkl"
FEATURES = ["heure", "jour_semaine", "mois", "est_weekend", "jour_ferie", "temperature"]
JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]


def preparer_modele() -> None:
    """model.pkl n'est pas dans Git : on le fabrique au premier démarrage du Space.

    C'est la même séquence que dans le Dockerfile et la CI :
    données -> modèle v1 -> réentraînement (v2 promu s'il est meilleur).
    """
    if os.path.exists(MODEL_PATH):
        return
    print("model.pkl absent : génération des données puis entraînement...", flush=True)
    os.makedirs("data", exist_ok=True)
    for script in ("generate_data.py", "train.py", "retrain.py"):
        subprocess.run([sys.executable, f"src/{script}"], check=True)


preparer_modele()

_model = None


def charger_modele():
    """Charge le modèle à la demande (le calcul GPU peut tourner dans un autre processus)."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


@gpu
def calculer(x_point: pd.DataFrame, x_jour: pd.DataFrame):
    """Le calcul du modèle. Marquée @gpu pour la règle ZeroGPU ; tourne en fait sur CPU.

    Elle ne renvoie que des nombres simples : les résultats passent d'un processus à
    l'autre, donc on évite d'y renvoyer des objets complexes (comme un graphique).
    """
    modele = charger_modele()
    return float(modele.predict(x_point)[0]), [float(v) for v in modele.predict(x_jour)]


def _ligne(heure: int, jour_semaine: int, mois: int, ferie: bool, temperature: float) -> dict:
    return {
        "heure": heure,
        "jour_semaine": jour_semaine,
        "mois": mois,
        "est_weekend": int(jour_semaine >= 5),
        "jour_ferie": int(ferie),
        "temperature": temperature,
    }


def predire(heure, jour, mois, ferie, temperature):
    """Prédit la consommation pour les conditions choisies, et trace les 24 h."""
    heure, mois, temperature = int(heure), int(mois), float(temperature)
    jour_semaine = JOURS.index(jour)

    X = pd.DataFrame([_ligne(heure, jour_semaine, mois, ferie, temperature)])[FEATURES]

    # Même modèle, mais pour chacune des 24 heures : on voit apparaître les deux pics.
    heures = list(range(24))
    X_jour = pd.DataFrame(
        [_ligne(h, jour_semaine, mois, ferie, temperature) for h in heures]
    )[FEATURES]
    valeur, courbe = calculer(X, X_jour)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(heures, courbe, marker="o", markersize=3)
    ax.axvline(heure, linestyle="--", alpha=0.4)
    ax.scatter([heure], [valeur], s=70, zorder=3)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Heure de la journée")
    ax.set_ylabel("Consommation (kWh)")
    ax.set_title(f"{jour}, {temperature:.1f} °C : profil sur 24 h")
    fig.tight_layout()
    plt.close(fig)

    return f"{valeur:.2f} kWh", fig


with gr.Blocks(title="Prédiction de consommation électrique") as demo:
    gr.Markdown(
        "# Prédiction de consommation électrique\n"
        "Contexte JIRAMA (Madagascar). Choisis des conditions et le modèle prédit la "
        "consommation horaire."
    )
    with gr.Row():
        with gr.Column():
            heure = gr.Slider(0, 23, value=19, step=1, label="Heure")
            jour = gr.Dropdown(JOURS, value="Mercredi", label="Jour de la semaine")
            mois = gr.Slider(1, 12, value=1, step=1, label="Mois")
            temperature = gr.Slider(5, 40, value=28, step=0.5, label="Température (°C)")
            ferie = gr.Checkbox(label="Jour férié")
            bouton = gr.Button("Prédire", variant="primary")
        with gr.Column():
            resultat = gr.Textbox(label="Consommation prédite")
            courbe = gr.Plot(label="Profil sur 24 h")

    bouton.click(
        predire,
        inputs=[heure, jour, mois, ferie, temperature],
        outputs=[resultat, courbe],
        api_name="predict",
    )
    gr.Markdown(
        "*Les données d'entraînement sont simulées : cette démo illustre un pipeline MLOps "
        "complet (DVC, MLflow, CI/CD, Docker, Evidently), pas une performance réelle.*"
    )

if __name__ == "__main__":
    demo.launch()
