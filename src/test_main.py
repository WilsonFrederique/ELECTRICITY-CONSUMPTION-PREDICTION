"""
test_main.py — Tests automatisés de l'API, exécutés par pytest.

Ces tests seront lancés automatiquement par GitHub Actions à chaque push
(voir .github/workflows/ci.yml). Ils utilisent le même modèle model.pkl
que celui présent dans le dépôt.
"""

from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_root_repond_200():
    """La route racine doit répondre et confirmer que l'API tourne."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_predict_avec_donnees_valides():
    """Une requête bien formée doit renvoyer une prédiction numérique positive."""
    payload = {
        "heure": 19,
        "jour_semaine": 2,
        "mois": 7,
        "est_weekend": 0,
        "jour_ferie": 0,
        "temperature": 15.5,
    }
    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "consommation_predite_kwh" in data
    # La consommation prédite doit être un nombre positif (une valeur négative
    # signalerait un bug, la consommation électrique ne peut pas être négative).
    assert data["consommation_predite_kwh"] > 0


def test_predict_rejette_heure_invalide():
    """Une heure hors de l'intervalle 0-23 doit être rejetée par la validation Pydantic."""
    payload = {
        "heure": 25,  # invalide
        "jour_semaine": 2,
        "mois": 7,
        "est_weekend": 0,
        "jour_ferie": 0,
        "temperature": 15.5,
    }
    response = client.post("/predict", json=payload)

    # 422 = "Unprocessable Entity", le code que FastAPI renvoie quand la
    # validation Pydantic échoue.
    assert response.status_code == 422


def test_predict_rejette_champ_manquant():
    """Une requête à laquelle il manque un champ obligatoire doit être rejetée."""
    payload = {
        "heure": 19,
        "jour_semaine": 2,
        # "mois" manquant volontairement
        "est_weekend": 0,
        "jour_ferie": 0,
        "temperature": 15.5,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
