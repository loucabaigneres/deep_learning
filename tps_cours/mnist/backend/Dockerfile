# 1. On part d'une image Python officielle très légère (slim)
FROM python:3.11-slim

# 2. On définit le dossier de travail à l'intérieur du conteneur
WORKDIR /app

# 3. On copie d'abord le fichier des dépendances pour optimiser le cache Docker
COPY requirements.txt .

# 4. On installe les dépendances sans garder les fichiers temporaires (--no-cache-dir)
RUN pip install --no-cache-dir -r requirements.txt

# 5. On copie le code de l'API et le modèle ONNX unifié
COPY main.py .
COPY mnist_mlp_standalone.onnx .

# 6. On indique que le conteneur va écouter sur le port 8000
EXPOSE 8000

# 7. La commande pour lancer l'API au démarrage du conteneur
# On force le host à 0.0.0.0 pour que l'API soit accessible depuis l'extérieur du conteneur
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
