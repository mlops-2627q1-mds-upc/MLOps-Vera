"""DVC stage `drift_reference`: what the drift service compares the served images with.

The drift service (`monitoring/drift/`, Alibi Detect) runs two-sample Kolmogorov-Smirnov tests
between the last served images and a reference. This stage writes that reference to
`models/drift_reference.npz`, which the image of the drift service contains:

- feature drift (are the images different from the training images?): the projection of the 512
  backbone features onto their first `n_components` principal components, fitted on the train
  split, and the train images projected with it; one KS test per component, with a Bonferroni
  correction;
- prediction drift (does the model answer differently?): the scores of the validation split,
  which the head was not trained on, and the decision threshold;
- the settings of the check (window, how often, p-value), so `params.yaml` is the only place to
  change them.

The images of a caption show the same scene, so the feature reference keeps one image per
caption: a KS test assumes independent observations. The stage also estimates how often the
check raises a false alarm, on windows of held-out images (validation and test splits, one per
caption), which come from the same distribution as the reference.
"""

import json
from pathlib import Path

import joblib
from loguru import logger
import mlflow
import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
import typer

from mlops_vera.config import (
    CLASSIFIER_PATH,
    EMBEDDINGS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    SPLITS_DIR,
    load_params,
)
from mlops_vera.modeling.captions import load_captions
from mlops_vera.modeling.train import load_split
from mlops_vera.tracking import stage_run, track_emissions

app = typer.Typer()

DRIFT_REFERENCE_PATH = MODELS_DIR / "drift_reference.npz"


def one_per_caption(captions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Index of one random image of each caption."""
    order = rng.permutation(len(captions))
    _, first = np.unique(captions[order], return_index=True)
    return np.sort(order[first])


def drifts(window: np.ndarray, reference: np.ndarray, p_val: float) -> bool:
    """Whether a KS test per column flags `window`, with a Bonferroni correction.

    The same rule as Alibi Detect's `KSDrift(correction="bonferroni")` in the drift service."""
    n_tests = reference.shape[1]
    p_values = [ks_2samp(window[:, j], reference[:, j]).pvalue for j in range(n_tests)]
    return min(p_values) < p_val / n_tests


def false_alarm_rate(windows, reference: np.ndarray, p_val: float) -> float:
    """Share of `windows`, drawn without drift, that the check flags."""
    flags = [drifts(window, reference, p_val) for window in windows]
    return sum(flags) / len(flags)


def build_reference(
    X_train: np.ndarray,
    captions_train: np.ndarray,
    scores_val: np.ndarray,
    threshold: float,
    p: dict,
) -> tuple[dict[str, np.ndarray], PCA]:
    """Arrays of `drift_reference.npz`, and the fitted projection."""
    pca = PCA(n_components=p["n_components"], random_state=p["seed"]).fit(X_train)
    rng = np.random.default_rng(p["seed"])
    reference = {
        "pca_mean": pca.mean_.astype(np.float32),
        "pca_components": pca.components_.astype(np.float32),
        "x_ref": pca.transform(X_train[one_per_caption(captions_train, rng)]).astype(np.float32),
        "score_ref": scores_val.astype(np.float32),
        "threshold": np.float32(threshold),
        "window": np.int64(p["window"]),
        "check_every": np.int64(p["check_every"]),
        "p_val": np.float32(p["p_val"]),
    }
    return reference, pca


@app.command()
@track_emissions
def main(  # pylint: disable=too-many-locals  # one linear script: load, build, check, save, log
    embeddings_dir: Path = EMBEDDINGS_DIR,
    splits_dir: Path = SPLITS_DIR,
    model_path: Path = CLASSIFIER_PATH,
    output_path: Path = DRIFT_REFERENCE_PATH,
    metrics_path: Path = METRICS_DIR / "drift_reference.json",
    experiment: str = "vera-monitoring",
):
    """Write the reference of the drift service and estimate its false alarm rate."""
    p = load_params("drift")
    X = {split: load_split(embeddings_dir, split)[0] for split in ("train", "val", "test")}
    captions = {split: load_captions(embeddings_dir, splits_dir, split) for split in X}
    bundle = joblib.load(model_path)
    scores = {split: bundle["model"].predict_proba(X[split])[:, 1] for split in ("val", "test")}
    reference, pca = build_reference(
        X["train"], captions["train"], scores["val"], bundle["threshold"], p
    )

    # Windows without drift: held-out images, one per caption, as independent as served images
    rng = np.random.default_rng(p["seed"] + 1)
    held_out = pca.transform(np.vstack([X["val"], X["test"]])).astype(np.float32)
    held_out_captions = np.concatenate([captions["val"], captions["test"]])
    feature_windows, score_windows = [], []
    for _ in range(p["n_false_alarm_windows"]):
        independent = one_per_caption(held_out_captions, rng)
        size = min(p["window"], len(independent))
        feature_windows.append(held_out[rng.choice(independent, size, replace=False)])
        score_windows.append(rng.choice(scores["test"], p["window"]).reshape(-1, 1))
    metrics = {
        "n_reference_features": len(reference["x_ref"]),
        "n_reference_scores": len(reference["score_ref"]),
        "n_components": p["n_components"],
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "reference_ai_share": float(np.mean(scores["val"] >= bundle["threshold"])),
        # Expected to stay near p_val or below: the Bonferroni correction is conservative
        "false_alarm_rate_features": false_alarm_rate(
            feature_windows, reference["x_ref"], p["p_val"]
        ),
        "false_alarm_rate_scores": false_alarm_rate(
            score_windows, reference["score_ref"].reshape(-1, 1), p["p_val"]
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **reference)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), newline="\n")

    with stage_run("drift_reference", experiment, inputs=("data/processed/embeddings",)):
        mlflow.log_params({f"drift.{k}": v for k, v in p.items()})
        mlflow.log_metrics(metrics)
    logger.success(f"Drift reference -> {output_path}: {metrics}")


if __name__ == "__main__":
    app()
