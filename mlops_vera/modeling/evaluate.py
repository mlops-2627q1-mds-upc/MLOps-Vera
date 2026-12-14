"""DVC stage `evaluate`: final evaluation of the trained model on the held-out test split.

The model never saw the test split: `train` fits the head on the train split and tunes the
decision threshold on validation, where the model was also chosen. The test results are therefore
an unbiased estimate of how the deployed model performs (NFR-10). Nothing is tuned here: the
stage scores the test images with `models/classifier.joblib`, at the threshold stored in it.

- Metrics: those of the model card (`train.evaluate`), overall and for each generator.
- Uncertainty: a 95% bootstrap confidence interval for every metric. As in the leave-one-generator-
  out stage (`logo`), it resamples whole captions, since images of the same caption show the same
  scene and their errors are correlated; with the same seed and number of resamples, its interval
  of the balanced accuracy is exactly the one `logo.bootstrap_ci` computes.
- Outputs: `reports/metrics/test_metrics.json`, a DVC metric versioned in Git with the model it
  describes, and an MLflow run in its own experiment, `vera-evaluation`, so the runs compared
  while choosing a model never show test results.

The model tests (`tests/test_model.py`) check the model-card targets on the test split (NFR-12).
"""

import json
from pathlib import Path

import joblib
from loguru import logger
import mlflow
import numpy as np
import pandas as pd
import typer

from mlops_vera.config import (
    CLASSIFIER_PATH,
    EMBEDDINGS_DIR,
    METRICS_DIR,
    SPLITS_DIR,
    load_params,
)
from mlops_vera.modeling.captions import load_captions
from mlops_vera.modeling.train import (
    GENERATORS,
    evaluate,
    load_split,
    plot_confusion_matrix,
    plot_pr_curve,
)
from mlops_vera.tracking import stage_run, track_emissions

app = typer.Typer()


def bootstrap_intervals(
    y: np.ndarray,
    generator: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    groups: np.ndarray,
    p: dict,
) -> tuple[dict, dict]:
    """95% percentile bootstrap interval of every metric of `evaluate`, as (lows, highs).

    Draws `p["n_bootstrap"]` resamples of whole `groups` (captions) with replacement, seeded with
    `p["seed"]`, as `logo.bootstrap_ci` does; resamples that miss a class are skipped."""
    rng = np.random.default_rng(p["seed"])
    members = [np.flatnonzero(groups == c) for c in np.unique(groups)]
    resamples = []
    for _ in range(p["n_bootstrap"]):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[idx])) == 2:
            resamples.append(evaluate(y[idx], generator[idx], scores[idx], threshold))
    table = pd.DataFrame(resamples)  # a generator missing from a resample is NaN there
    low, high = np.nanpercentile(table, [2.5, 97.5], axis=0)
    return dict(zip(table, low.tolist())), dict(zip(table, high.tolist()))


def with_intervals(metrics: dict, low: dict, high: dict) -> dict:
    """Metrics of `evaluate` with their intervals, the recall of each generator apart."""
    estimates = {k: {"value": v, "ci_low": low[k], "ci_high": high[k]} for k, v in metrics.items()}
    per_generator = {
        name: estimates.pop(f"recall_{name}")
        for name in GENERATORS.values()
        if f"recall_{name}" in estimates
    }
    return {"metrics": estimates, "recall_per_generator": per_generator}


@app.command()
@track_emissions
def main(
    embeddings_dir: Path = EMBEDDINGS_DIR,
    splits_dir: Path = SPLITS_DIR,
    model_path: Path = CLASSIFIER_PATH,
    metrics_path: Path = METRICS_DIR / "test_metrics.json",
    experiment: str = "vera-evaluation",
):  # pylint: disable=too-many-locals  # one linear script: score, bootstrap, save, log
    """Score the held-out test split with the trained model and log the results."""
    p = load_params("evaluate")
    info = json.loads((embeddings_dir / "info.json").read_text())
    X, y, generator = load_split(embeddings_dir, "test")
    captions = load_captions(embeddings_dir, splits_dir, "test")
    bundle = joblib.load(model_path)
    threshold = float(bundle["threshold"])  # tuned on validation by `train`

    scores = bundle["model"].predict_proba(X)[:, 1]
    metrics = evaluate(y, generator, scores, threshold)
    low, high = bootstrap_intervals(y, generator, scores, threshold, captions, p)
    n_ai = int(np.count_nonzero(y))  # y is 1 for AI-generated images
    results = {
        "threshold": threshold,
        "test_split": {
            "images": {"real": len(y) - n_ai, "ai_generated": n_ai},
            "captions": len(np.unique(captions)),
            **with_intervals(metrics, low, high),
        },
    }
    logger.info(f"Test metrics (threshold {threshold:.3f}): {metrics}")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2), newline="\n")

    inputs = ("data/processed/embeddings", "data/processed/splits", "models/classifier.joblib")
    with stage_run("evaluate", experiment, f"{info['backbone']}-test", inputs=inputs) as run:
        mlflow.log_params({f"evaluate.{k}": v for k, v in p.items()})
        mlflow.log_param("embed.backbone", info["backbone"])
        mlflow.set_tag("backbone_weights", info["weights"])
        mlflow.log_metric("threshold", threshold)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        mlflow.log_metrics({f"test_{k}_ci_low": v for k, v in low.items()})
        mlflow.log_metrics({f"test_{k}_ci_high": v for k, v in high.items()})
        pred = (scores >= threshold).astype(int)
        mlflow.log_figure(plot_confusion_matrix(y, pred), "test_confusion_matrix.png")
        mlflow.log_figure(plot_pr_curve(y, scores), "test_pr_curve.png")

    logger.success(f"Test metrics -> {metrics_path}; MLflow run {run.info.run_id}")


if __name__ == "__main__":
    app()
