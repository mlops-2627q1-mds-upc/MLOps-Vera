"""JSON answers of the API, which FastAPI checks and documents at `/docs`."""

from typing import Literal

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Decision on one image (FR-1, FR-2) and what it depends on (NFR-10)."""

    label: Literal["real", "ai_generated"] = Field(
        description="Decision: `ai_generated` if the score reaches the threshold",
        examples=["ai_generated"],
    )
    score: float = Field(
        ge=0, le=1, description="Probability that the image is AI-generated", examples=[0.93]
    )
    threshold: float = Field(
        ge=0, le=1, description="Lowest score labelled `ai_generated`", examples=[0.57]
    )
    model_version: str = Field(
        description="Git commit of the release that answered", examples=["b818d14"]
    )


class StatusResponse(BaseModel):
    """Answer of a health or readiness check that passes."""

    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    """Answer to a request that fails."""

    detail: str = Field(examples=["What went wrong, in one sentence"])
