from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


from backend.app.routes import crop, diseases, chatbot

app = FastAPI(title="AgroSmart 360 API")

# ✅ Allow frontend (React) to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Change to frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Routers
app.include_router(crop.router, prefix="/crop", tags=["Crop Recommendation"])
app.include_router(diseases.router, prefix="/diseases", tags=["Disease Detection"])
app.include_router(chatbot.router, prefix="/chatbot", tags=["Chatbot"])

@app.get("/")
def home():
    return {"message": "Welcome to AgroSmart 360 API 🌾"}
