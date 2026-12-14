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


class Estimate(BaseModel):
    """A metric on the test split, with its 95% confidence interval."""

    value: float = Field(ge=0, le=1, description="Value on the test split")
    ci_low: float = Field(ge=0, le=1, description="Lower end of the 95% confidence interval")
    ci_high: float = Field(ge=0, le=1, description="Upper end of the 95% confidence interval")


class Metrics(BaseModel):
    """Metrics of the model card on the test split; the targets are requirements MR-1 to MR-3."""

    balanced_accuracy: Estimate = Field(
        description="Mean of the recalls of both classes (target ≥ 0.85)"
    )
    f1_macro: Estimate = Field(description="Mean of the F1 scores of both classes (target ≥ 0.85)")
    recall_real: Estimate = Field(
        description="Share of real photos labelled `real` (target ≥ 0.80)"
    )
    pr_auc_real: Estimate = Field(
        description="Area under the precision-recall curve of the real photos (target ≥ 0.90)"
    )
    recall_ai: Estimate = Field(description="Share of AI-generated images labelled `ai_generated`")
    roc_auc: Estimate = Field(
        description="Area under the ROC curve: how well the score separates the classes"
    )


class ImageCounts(BaseModel):
    """Number of images of each class."""

    real: int = Field(ge=0)
    ai_generated: int = Field(ge=0)


class HeldOutResults(BaseModel):
    """Results on the held-out test split, which neither training nor model selection used.

    The confidence intervals come from a bootstrap that resamples whole captions, as the images of
    a caption show the same scene."""

    images: ImageCounts
    captions: int = Field(ge=0, description="Captions the test images were made from")
    metrics: Metrics
    recall_per_generator: dict[str, Estimate] = Field(
        description="Share of the images of each generator labelled `ai_generated` (target ≥ 0.80)"
    )


def _estimate(value: float, low: float, high: float) -> dict:
    return {"value": value, "ci_low": low, "ci_high": high}


class ModelResponse(BaseModel):
    """The deployed model (NFR-10): its version, threshold and results on the test split."""

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "model_version": "b818d14",
                    "threshold": 0.57,
                    "test_split": {
                        "images": {"real": 188, "ai_generated": 940},
                        "captions": 120,
                        "metrics": {
                            "balanced_accuracy": _estimate(0.931, 0.905, 0.956),
                            "f1_macro": _estimate(0.889, 0.842, 0.931),
                            "recall_real": _estimate(0.931, 0.892, 0.965),
                            "pr_auc_real": _estimate(0.943, 0.905, 0.969),
                            "recall_ai": _estimate(0.932, 0.89, 0.965),
                            "roc_auc": _estimate(0.983, 0.971, 0.992),
                        },
                        "recall_per_generator": {
                            "sd21": _estimate(0.867, 0.795, 0.932),
                            "sdxl": _estimate(0.995, 0.984, 1.0),
                            "sd3": _estimate(0.926, 0.863, 0.973),
                            "dalle3": _estimate(0.947, 0.883, 0.989),
                            "midjourney": _estimate(0.926, 0.86, 0.978),
                        },
                    },
                }
            ]
        }
    }

    model_version: str = Field(description="Git commit of the release, as in `POST /predict`")
    threshold: float = Field(
        ge=0, le=1, description="Lowest score labelled `ai_generated`, tuned on validation"
    )
    test_split: HeldOutResults


class StatusResponse(BaseModel):
    """Answer of a health or readiness check that passes."""

    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    """Answer to a request that fails."""

    detail: str = Field(examples=["What went wrong, in one sentence"])
