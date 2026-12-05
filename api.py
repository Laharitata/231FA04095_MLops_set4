import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Air Quality Classification API",
    description="Predict air quality using environmental parameters",
    version="1.0"
)

# Load trained model
model = joblib.load("models/air_quality_model.pkl")


class AirQuality(BaseModel):
    temperature_c: float
    humidity_pct: float
    pm25: float
    pm10: float
    no2: float
    wind_speed: float


@app.get("/")
def home():
    return {"message": "Air Quality API Running Successfully"}


@app.post("/predict")
def predict(data: AirQuality):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = model.predict(input_data)

    return {
        "Predicted Air Quality": str(prediction[0])
    }