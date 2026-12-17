from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionInput(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {
        "air_temperature_k": 298.1, "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551, "torque_nm": 42.8,
        "tool_wear_min": 12, "product_type": "M"
    }})
    air_temperature_k: float = Field(ge=250, le=400)
    process_temperature_k: float = Field(ge=250, le=450)
    rotational_speed_rpm: float = Field(ge=0, le=10000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: float = Field(ge=0, le=1000)
    product_type: Literal["L", "M", "H"] = "M"


class PredictionOutput(BaseModel):
    prediction: int
    label: str
    failure_probability: float
    model_version: str
    request_id: str


class BatchPredictionOutput(BaseModel):
    predictions: list[PredictionOutput]
    total: int

