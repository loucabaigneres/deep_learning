from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
import numpy as np
from PIL import Image
import io


app = FastAPI()

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

session = ort.InferenceSession("models/trashnet_resnet.onnx")
input_name = session.get_inputs()[0].name

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
  # Image read
  image_bytes = await file.read()
  image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

  # Preprocessing
  image = image.resize((224, 224), Image.Resampling.LANCZOS)
  image_array = np.array(image).astype(np.float32) / 255.0

  # Normalization ImageNet (mean and std)
  mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
  std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
  image_array = (image_array - mean) / std

  # PyTorch expects (Channel, Height, Width) format, whereas Numpy uses (Height, Width, Channel). We need to transpose the dimensions.
  image_array = np.transpose(image_array, (2, 0, 1))

  # Add batch dimension
  img_tensor = np.expand_dims(image_array, axis=0)

  # Inference with ONNX Runtime
  raw_predictions = session.run(None, {input_name: img_tensor})
  logits = raw_predictions[0]

  # Extract result
  predicted_idx = int(np.argmax(logits))
  predicted_class = CLASSES[predicted_idx]

  return {
    "class": predicted_class,
    "confidence": float(np.max(logits)) # Brut confidence score
  }
