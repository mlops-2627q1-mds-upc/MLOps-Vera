"""Tests for the `evaluate` stage (final evaluation of the model on the test split).

Uses small synthetic embeddings and a throw-away SQLite MLflow store, so no network is needed.
`tests/test_model.py` runs the stage on the real model and test split.
"""

import json
from types import SimpleNamespace

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

from mlops_vera.modeling import evaluate as evaluate_stage
from mlops_vera.modeling.evaluate import bootstrap_intervals, with_intervals
from mlops_vera.modeling.logo import bootstrap_ci
from mlops_vera.modeling.train import (
    GENERATORS,
    build_model,
    evaluate,
    tune_threshold,
    with_threshold,
)
from tests.test_train import _synthetic_split

RESAMPLING = {"n_bootstrap": 200, "seed": 3}  # the `evaluate` section of params.yaml


def _noisy_test_split(n_captions: int, rng: np.random.Generator):
    """(y, generator, scores, captions): an image per source and caption, ~85% classified right."""
    generator = np.tile(np.arange(6), n_captions)
    y = (generator > 0).astype(int)
    captions = np.repeat([f"caption {i}" for i in range(n_captions)], 6)
    high = (rng.random(len(y)) < 0.85) == y.astype(bool)  # right for AI, wrong for real images
    scores = np.where(high, rng.uniform(0.6, 1, len(y)), rng.uniform(0, 0.4, len(y)))
    return y, generator, scores, captions


def test_bootstrap_intervals_are_those_of_the_logo_stage():
    y, generator, scores, captions = _noisy_test_split(40, np.random.default_rng(0))
    low, high = bootstrap_intervals(y, generator, scores, 0.5, captions, RESAMPLING)
    pred = (scores >= 0.5).astype(int)
    expected = bootstrap_ci(y, pred, captions, n_resamples=200, seed=3)
    assert (low["balanced_accuracy"], high["balanced_accuracy"]) == expected


def test_bootstrap_intervals_cover_every_metric():
    y, generator, scores, captions = _noisy_test_split(40, np.random.default_rng(0))
    metrics = evaluate(y, generator, scores, 0.5)
    low, high = bootstrap_intervals(y, generator, scores, 0.5, captions, RESAMPLING)
    assert set(low) == set(high) == set(metrics)  # every generator included
    for name, value in metrics.items():
        assert low[name] < value < high[name], name  # 40 captions: every estimate is uncertain
    assert bootstrap_intervals(y, generator, scores, 0.5, captions, RESAMPLING) == (low, high)


def test_with_intervals_puts_the_recall_of_each_generator_apart():
    metrics = {"balanced_accuracy": 0.9, "recall_real": 0.8, "recall_sd3": 0.7, "recall_sdxl": 1.0}
    low = {"balanced_accuracy": 0.85, "recall_real": 0.7, "recall_sd3": 0.6, "recall_sdxl": 0.9}
    high = {"balanced_accuracy": 0.95, "recall_real": 0.9, "recall_sd3": 0.8, "recall_sdxl": 1.0}
    results = with_intervals(metrics, low, high)
    assert results == {
        "metrics": {
            "balanced_accuracy": {"value": 0.9, "ci_low": 0.85, "ci_high": 0.95},
            "recall_real": {"value": 0.8, "ci_low": 0.7, "ci_high": 0.9},
        },
        "recall_per_generator": {
            "sdxl": {"value": 1.0, "ci_low": 0.9, "ci_high": 1.0},
            "sd3": {"value": 0.7, "ci_low": 0.6, "ci_high": 0.8},
        },
    }
    assert list(results["recall_per_generator"]) == ["sdxl", "sd3"]  # the order of GENERATORS


@pytest.fixture(name="stage_inputs")
def fixture_stage_inputs(tmp_path) -> SimpleNamespace:
    """The test split alone, as the stage needs nothing else, and a model saved by `train` whose
    threshold is far from the best one on the test split."""
    rng = np.random.default_rng(0)
    inputs = SimpleNamespace(embeddings=tmp_path / "embeddings", splits=tmp_path / "splits")
    inputs.embeddings.mkdir()
    inputs.splits.mkdir()
    X, inputs.y, inputs.generator = _synthetic_split(12, rng)
    image_id = np.array([f"test_{i}" for i in range(len(X))])
    np.savez(
        inputs.embeddings / "test.npz",
        X=X,
        y=inputs.y,
        generator=inputs.generator,
        image_id=image_id,
    )
    captions = [f"caption {j}" for j in np.tile(np.arange(12), 6)]  # an image per source
    pd.DataFrame({"image_id": image_id, "caption": captions}).to_csv(
        inputs.splits / "test.csv", index=False
    )
    (inputs.embeddings / "info.json").write_text(json.dumps({"backbone": "toy", "weights": None}))

    X_train, y_train, _ = _synthetic_split(30, rng)
    model = build_model({"C": 1.0, "class_weight": None, "max_iter": 1000, "seed": 0})
    model.fit(X_train, y_train)
    inputs.scores = model.predict_proba(X)[:, 1]
    inputs.threshold = float(np.median(inputs.scores))
    inputs.model = tmp_path / "model.joblib"
    classifier = with_threshold(model, inputs.threshold, X_train, y_train)
    joblib.dump(
        {"model": classifier, "threshold": inputs.threshold, "backbone": "toy"}, inputs.model
    )
    return inputs


def test_main_scores_the_test_split_at_the_threshold_of_the_model(
    tmp_path, monkeypatch, stage_inputs
):
    monkeypatch.setattr(evaluate_stage, "load_params", lambda section: RESAMPLING)
    evaluate_stage.main(
        embeddings_dir=stage_inputs.embeddings,
        splits_dir=stage_inputs.splits,
        model_path=stage_inputs.model,
        metrics_path=tmp_path / "metrics" / "test_metrics.json",
        experiment="test",
    )

    results = json.loads((tmp_path / "metrics" / "test_metrics.json").read_text())
    y, generator, scores = stage_inputs.y, stage_inputs.generator, stage_inputs.scores
    assert results["threshold"] == stage_inputs.threshold
    test = results["test_split"]
    assert test["images"] == {"real": 12, "ai_generated": 60} and test["captions"] == 12
    expected = evaluate(y, generator, scores, stage_inputs.threshold)
    tuned = evaluate(y, generator, scores, tune_threshold(y, scores))
    # Nothing is tuned on the test split: a threshold tuned there would do better
    assert test["metrics"]["balanced_accuracy"]["value"] < tuned["balanced_accuracy"]
    assert list(test["recall_per_generator"]) == list(GENERATORS.values())
    estimates = test["metrics"] | {
        f"recall_{g}": e for g, e in test["recall_per_generator"].items()
    }
    assert set(estimates) == set(expected)
    for name, estimate in estimates.items():
        assert estimate["value"] == expected[name], name
        assert estimate["ci_low"] <= estimate["value"] <= estimate["ci_high"], name

    run = mlflow.search_runs(experiment_names=["test"], output_format="list")[0]
    assert run.info.run_name == "toy-test"
    assert run.data.tags["dvc.stage"] == "evaluate"
    assert run.data.params["evaluate.n_bootstrap"] == "200"
    assert run.data.metrics["threshold"] == stage_inputs.threshold
    assert run.data.metrics["test_recall_sd3"] == expected["recall_sd3"]
    ci_low = test["metrics"]["balanced_accuracy"]["ci_low"]
    assert run.data.metrics["test_balanced_accuracy_ci_low"] == ci_low
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)}
    assert artifacts == {"test_confusion_matrix.png", "test_pr_curve.png"}
