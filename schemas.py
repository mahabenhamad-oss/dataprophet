from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    genre_bota: str
    espece: str
    stadededeveloppement: str
    hauteurarbre: str
    typenature: str

    latitude: float | None = Field(ge=-90, le=90)
    longitude: float | None = Field(ge=-180, le=180)


class PredictionResponse(BaseModel):
    prediction: float
    label: str