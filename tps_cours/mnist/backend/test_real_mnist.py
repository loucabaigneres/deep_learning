import torch
import torchvision
from torchvision.transforms import ToPILImage
import requests
import os

# 1. Chargement du vrai dataset de test
dataset_test = torchvision.datasets.MNIST(root="./data", train=False, download=True)
to_pil = ToPILImage()

os.makedirs("real_mnist_samples", exist_ok=True)
print("Envoi de vraies images MNIST à l'API...\n")

# On va chercher un exemple de chaque chiffre (0 à 9)
found_digits = {}
for img, label in dataset_test:
    if label not in found_digits:
        found_digits[label] = img
    if len(found_digits) == 10:
        break

# Envoi des images à l'API
for digit in range(10):
    img = found_digits[digit]
    img_path = f"real_mnist_samples/true_{digit}.png"
    img.save(img_path)
    
    # Envoi de la vraie image manuscrite à l'API FastAPI
    with open(img_path, "rb") as f:
        response = requests.post("http://127.0.0.1:8000/predict", files={"file": f})
    
    if response.status_code == 200:
        prediction = response.json()["prediction"]
        status_icon = "✅" if prediction == digit else "❌"
        print(f"Vrai Chiffre : {digit} -> API Prédit : {prediction} {status_icon}")
    else:
        print(f"Erreur HTTP {response.status_code} sur le chiffre {digit}")
