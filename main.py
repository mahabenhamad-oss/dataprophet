
from fastapi import FastAPI
from schemas import CustomerFeatures, PredictionResponse
import pandas as pd
import mlflow

app = FastAPI(
    title="DataProphet API",
    description="API de prédiction de l'année de plantation des arbres",
    version="1.0.0"
)

# Connexion au serveur MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Chargement du modèle depuis le Registry
model = mlflow.pyfunc.load_model(
    "models:/DataProphet@production"
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    data = pd.DataFrame([features.model_dump()])

    prediction = float(model.predict(data)[0])

    return PredictionResponse(
        prediction=prediction,
        label=f"Année de plantation estimée : {round(prediction)}"
    )
