# Utilisation d'une image Python légère
FROM python:3.11-slim

# Définition du dossier de travail dans le conteneur
WORKDIR /app

# Copie et installation des dépendances (optimisation du cache Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code de l'API et du modèle ONNX
COPY main.py .
COPY models/ ./models/

# Ouverture du port 8000
EXPOSE 8000

# Commande de lancement de l'API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
