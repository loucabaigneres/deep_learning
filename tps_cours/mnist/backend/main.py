from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
from PIL import Image
import io

app = FastAPI(title="MNIST ONNX API", description="API de prédiction de chiffres manuscrits")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # En production, on mettrait l'URL exacte du frontend au lieu de "*"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Chargement du modèle ONNX au démarrage de l'API
# On utilise la session ONNX Runtime, beaucoup plus légère que PyTorch
MODEL_PATH = "mnist_mlp_standalone.onnx"
session = ort.InferenceSession(MODEL_PATH)

# On récupère le nom de l'entrée attendue par le modèle ('input_image')
input_name = session.get_inputs()[0].name

@app.get("/")
def home():
    return {"message": "L'API MNIST est en ligne. Utilisez le point de terminaison /predict"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 2. Lecture de l'image envoyée par l'utilisateur
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    # 3. Prétraitement de l'image (Preprocessing)
    # On force la conversion en niveaux de gris ('L') et le redimensionnement en 28x28
    image = image.convert('L').resize((28, 28), Image.Resampling.LANCZOS)
    img_array = np.array(image, dtype=np.float32)
    if np.mean(img_array) > 127:
        img_array = 255.0 - img_array
    
    Image.fromarray(img_array.astype(np.uint8)).save("debug_api_input.png")

    img_array /= 255.0  # Normalisation pour que les valeurs soient entre 0 et 1

    # Ajout des dimensions de Batch et de Canal pour obtenir la forme [1, 1, 28, 28]
    img_tensor = np.expand_dims(img_array, axis=(0, 1))
    
    # 4. Inférence avec ONNX Runtime
    raw_predictions = session.run(None, {input_name: img_tensor})
    
    # Les prédictions sont sous forme de liste de tableaux. On extrait le premier résultat.
    logits = raw_predictions[0]
    
    # Équivalent du argmax pour obtenir la classe avec le score le plus élevé
    predicted_digit = int(np.argmax(logits))
    
    # 5. Retour du résultat au format JSON
    return {
        "prediction": predicted_digit,
        "status": "success"
    }
