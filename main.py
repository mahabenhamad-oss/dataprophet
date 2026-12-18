from fastapi import FastAPI
from schemas import CustomerFeatures, PredictionResponse

app = FastAPI(
    title="DataProphet API",
    description="API de prédiction de l'année de plantation des arbres",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    prediction = 1993.0

    return PredictionResponse(
        prediction=prediction,
        label=f"Année de plantation estimée : {round(prediction)}"
    )