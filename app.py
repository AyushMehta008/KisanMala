import streamlit as st
import joblib
import numpy as np

# Load model and label encoder
model = joblib.load('crop_model.pkl')
le = joblib.load('label_encoder.pkl')  # Needed to decode numeric predictions

st.title("🌾 Crop Recommendation System")
st.markdown("Enter the soil and weather details to know which crop is most suitable for cultivation.")

# Input fields
N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=50)
P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=50)
K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=50)
temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=60.0)
ph = st.number_input("pH value", min_value=0.0, max_value=14.0, value=6.5)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=400.0, value=200.0)

if st.button("🌱 Predict Suitable Crop"):
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    
    # Predict numeric label
    pred_encoded = model.predict(features)
    
    # Convert numeric label back to crop name
    pred_label = le.inverse_transform(pred_encoded)
    
    st.success(f"✅ The most suitable crop to grow is **{pred_label[0].capitalize()}** 🌾")
