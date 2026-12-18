from fastapi import FastAPI

app = FastAPI(
    title="DataProphet API",
    description="API de prédiction de l'année de plantation des arbres",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {"status": "ok"}