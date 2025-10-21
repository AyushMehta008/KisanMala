from fastapi import APIRouter
from pydantic import BaseModel
import joblib
import numpy as np
import os

router = APIRouter()

# Load pre-trained crop model
model_path = os.path.join(os.path.dirname(__file__), "..", "models", "crop_model.pkl")
crop_model = joblib.load(model_path)

class CropInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

@router.post("/recommend")
def recommend_crop(data: CropInput):
    input_features = np.array([[data.N, data.P, data.K, data.temperature, data.humidity, data.ph, data.rainfall]])
    prediction = crop_model.predict(input_features)[0]
    return {"recommended_crop": prediction}
