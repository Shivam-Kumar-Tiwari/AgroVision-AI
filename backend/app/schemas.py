from typing import Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    experiment_id: str | None = None
    installed_models: int


class ModelStatus(BaseModel):
    id: str
    name: str
    status: Literal["missing", "installed", "ready", "error"]
    class_count: int = 0
    experiment_id: str | None = None
    message: str | None = None


class ClassPrediction(BaseModel):
    class_id: str
    species: str
    disease: str
    status: Literal["healthy", "diseased"]
    confidence: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    model_id: str
    model_name: str
    experiment_id: str
    prediction: ClassPrediction
    top_predictions: list[ClassPrediction]
    inference_ms: float = Field(ge=0)
    warning: str | None = None
