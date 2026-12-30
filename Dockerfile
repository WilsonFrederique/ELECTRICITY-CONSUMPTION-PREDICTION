# Image de base : Python léger (même version majeure que la CI)
FROM python:3.11-slim

# Dossier de travail dans le conteneur
WORKDIR /app

# 1) Dépendances d'abord : cette couche est mise en cache tant que
#    requirements-docker.txt ne change pas (builds suivants bien plus rapides).
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 2) Ensuite le code
COPY src/ ./src/

# MLflow cherche Git pour noter la version du code ; il n'y en a pas dans l'image, on coupe l'alerte.
ENV GIT_PYTHON_REFRESH=quiet

# 3) Pipeline complet : données -> modèle v1 -> réentraînement (v2 promu s'il est meilleur).
#    model.pkl et les données ne sont pas dans Git : on les génère pendant le
#    build, avec les mêmes scripts que la CI (seed fixé = résultat reproductible).
RUN mkdir -p data \
    && python src/generate_data.py \
    && python src/train.py \
    && python src/retrain.py

# Port sur lequel l'API écoute
EXPOSE 8000

# Commande lancée au démarrage du conteneur.
# ${PORT:-8000} : les hébergeurs (Render...) imposent le port via la variable
# d'environnement PORT ; en local elle n'existe pas, donc on retombe sur 8000.
# 0.0.0.0 est indispensable : sinon l'API n'est pas joignable depuis l'extérieur du conteneur.
CMD ["sh", "-c", "uvicorn src.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
