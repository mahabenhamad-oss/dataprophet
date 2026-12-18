from pydantic import BaseModel, Field, ConfigDict, field_validator


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    genre_bota: str | None = Field(...)
    espece: str | None = Field(...)
    stadededeveloppement: str | None = Field(...)
    hauteurarbre: str | None = Field(...)
    typenature: str | None = Field(...)

    latitude: float | None = Field(ge=-90, le=90)
    longitude: float | None = Field(ge=-180, le=180)
    @field_validator(
        "genre_bota",
        "espece",
        "stadededeveloppement",
        "hauteurarbre",
        "typenature",
        mode="before"
    )
    @classmethod
    def reject_empty_strings(cls, value):
        if isinstance(value, str) and not value.strip():
            raise ValueError("La chaîne ne peut pas être vide")
        return value


class PredictionResponse(BaseModel):
    prediction: float
    label: str
model_config = ConfigDict(extra="forbid")