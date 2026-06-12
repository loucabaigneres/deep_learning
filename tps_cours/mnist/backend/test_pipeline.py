import requests
import io
from PIL import Image, ImageDraw, ImageFont
import os

# Installation requise pour ce script : pip install requests pillow

# 1. Création d'un dossier temporaire pour inspecter visuellement les images si besoin
os.makedirs("generated_digits", exist_ok=True)

print("Démarrage du test d'intégration...\n")

for digit in range(10):
    # Alternance des styles de fond pour tester l'auto-inversion de l'API
    if digit % 2 == 0:
        bg_color = "white"
        text_color = "black"
    else:
        bg_color = "black"
        text_color = "white"

    # Création d'une image carrée de 100x100 pixels
    img = Image.new("L", (100, 100), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Essai de chargement d'une police système standard, sinon police par défaut
    try:
        font = ImageFont.truetype("arial.ttf", 65)
    except IOError:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 65)
        except IOError:
            font = ImageFont.load_default()

    # Centrage du texte dans l'image 100x100
    bbox = draw.textbbox((0, 0), str(digit), font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((100 - w) / 2, (100 - h) / 2 - bbox[1]), str(digit), fill=text_color, font=font)
    
    # Sauvegarde locale de l'image
    img_path = f"generated_digits/digit_{digit}.png"
    img.save(img_path)
    
    # 2. Envoi de l'image à l'API FastAPI
    with open(img_path, "rb") as f:
        response = requests.post("http://127.0.0.1:8000/predict", files={"file": f})
    
    if response.status_code == 200:
        result = response.json()
        prediction = result["prediction"]
        
        # Vérification du succès
        status_icon = "✅" if prediction == digit else "❌"
        print(f"Chiffre : {digit} | Style : {bg_color.upper():<5} -> API Prédit : {prediction} {status_icon}")
    else:
        print(f"Erreur avec le chiffre {digit} : {response.text}")

print("\nValidation terminée. Vous pouvez inspecter les images dans le dossier 'generated_digits/'.")
