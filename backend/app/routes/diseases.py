from fastapi import APIRouter, File, UploadFile
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os

router = APIRouter()

model_path = os.path.join(os.path.dirname(__file__), "..", "models", "disease_model.h5")
disease_model = load_model(model_path)

labels = ["Tomato Early Blight", "Tomato Late Blight", "Healthy"]  # Example classes

def preprocess_image(image: Image.Image):
    image = image.resize((128, 128))   # match model input
    image = np.array(image) / 255.0
    return np.expand_dims(image, axis=0)

@router.post("/detect")
async def detect_disease(file: UploadFile = File(...)):
    image = Image.open(file.file)
    processed = preprocess_image(image)
    preds = disease_model.predict(processed)
    idx = np.argmax(preds[0])
    confidence = float(preds[0][idx])
    return {"diseases": labels[idx], "confidence": round(confidence, 2)}
