"""Behavioural tests of the trained model (Milestone 3: model testing).

Unlike the unit tests of `train`, these run on the real pipeline artefacts: the saved classifier,
the embeddings and the images. They check that the model

- meets the model-card targets (MR-1 to MR-3) and detects every generator, on validation and on the
  held-out test split: a retrained model that misses them on the test split fails CI, so it is
  never deployed (NFR-12);
- has the test results that `reports/metrics/test_metrics.json` publishes (stage `evaluate`) and
  `GET /model` serves, which `dvc repro` reproduces within 0.001 (NFR-10, NFR-12);
- classifies at the threshold tuned on validation (MR-5), and retraining reproduces it (NFR-12);
- gives the same embeddings when an image goes through the serving path (`Predictor`: raw
  image -> `preprocess_image` -> backbone), i.e. no training/serving skew (FR-5);
- keeps its decision under perturbations that do not change whether an image is real or
  AI-generated: mirroring, JPEG re-compression, a brightness change and a smaller upload, each
  applied to the uploaded image before the serving path.

They are skipped when the artefacts are missing (run `uv run dvc pull` first), and can be
deselected with `pytest -m "not model"`.
"""

import io
import json

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
import pytest

from mlops_vera.config import (
    CLASSIFIER_PATH,
    EMBEDDINGS_DIR,
    METRICS_DIR,
    RAW_DEFACTIFY_DIR,
    SPLITS_DIR,
    load_params,
)
from mlops_vera.modeling import evaluate as evaluate_stage
from mlops_vera.modeling.predict import Predictor
from mlops_vera.modeling.train import GENERATORS, build_model, evaluate, load_split
from mlops_vera.tracking import flatten

SPLITS = ["val", "test"]
ARTEFACTS = [CLASSIFIER_PATH, SPLITS_DIR / "test.csv"]
ARTEFACTS += [EMBEDDINGS_DIR / f"{split}.npz" for split in ["train", *SPLITS]]
pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        not all(p.exists() for p in ARTEFACTS), reason="model artefacts missing: dvc pull"
    ),
]

# Model-card targets (MR-1 to MR-3) and minimum detection rate per generator
TARGETS = {"balanced_accuracy": 0.85, "f1_macro": 0.85, "recall_real": 0.80, "pr_auc_real": 0.90}
MIN_GENERATOR_RECALL = 0.80
# Images per class sampled from validation for the image-level tests, and the minimum share of
# decisions that must not change under each perturbation (measured: 0.96-0.99)
N_PER_CLASS = 60
MIN_AGREEMENT = 0.90


@pytest.fixture(name="bundle", scope="module")
def fixture_bundle() -> dict:
    return joblib.load(CLASSIFIER_PATH)


@pytest.fixture(name="splits", scope="module")
def fixture_splits() -> dict:
    """(X, y, generator) of the validation split and of the held-out test split."""
    return {split: load_split(EMBEDDINGS_DIR, split) for split in SPLITS}


@pytest.fixture(name="val", scope="module")
def fixture_val(splits):
    return splits["val"]


def _scores(bundle: dict, X: np.ndarray) -> np.ndarray:
    return bundle["model"].predict_proba(X)[:, 1]


@pytest.mark.parametrize("split", SPLITS)
def test_model_meets_model_card_targets(bundle, splits, split):
    X, y, generator = splits[split]
    metrics = evaluate(y, generator, _scores(bundle, X), bundle["threshold"])
    for name, target in TARGETS.items():
        assert metrics[name] >= target, f"{name} = {metrics[name]:.3f} < {target} on {split}"


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("generator", list(GENERATORS.values()))
def test_model_detects_every_generator(bundle, splits, split, generator):
    X, y, gen = splits[split]
    recall = evaluate(y, gen, _scores(bundle, X), bundle["threshold"])[f"recall_{generator}"]
    assert recall >= MIN_GENERATOR_RECALL, f"only {recall:.1%} of {generator} detected on {split}"


def test_published_test_results_are_reproduced(tmp_path):
    # The stage `evaluate` itself, on the saved model and the test split (MLflow: a local store)
    evaluate_stage.main(metrics_path=tmp_path / "test_metrics.json", experiment="test")
    published = json.loads((METRICS_DIR / "test_metrics.json").read_text())
    reproduced = json.loads((tmp_path / "test_metrics.json").read_text())
    # NFR-12: within 0.001, as on another machine, whose BLAS rounds the last float32 digits
    assert flatten(reproduced) == pytest.approx(flatten(published), abs=1e-3)


def test_saved_model_classifies_at_the_tuned_threshold(bundle, val):
    X = val[0]
    assert 0 < bundle["threshold"] < 1 and bundle["threshold"] != 0.5  # tuned, not default
    expected = (_scores(bundle, X) >= bundle["threshold"]).astype(int)
    np.testing.assert_array_equal(bundle["model"].predict(X), expected)


def test_retraining_reproduces_the_saved_model(bundle, val):
    X_train, y_train, _ = load_split(EMBEDDINGS_DIR, "train")
    retrained = build_model(load_params("train")).fit(X_train, y_train)
    # Each machine's BLAS rounds the last float32 digits differently, so a model trained
    # elsewhere differs by ~1e-6; 1e-4 absorbs that and still catches real changes.
    np.testing.assert_allclose(
        retrained.predict_proba(val[0])[:, 1], _scores(bundle, val[0]), atol=1e-4
    )


# ------------------------------------------------------------------ image-level (serving path)


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@pytest.fixture(name="predictor", scope="module")
def fixture_predictor():
    """Serving path of the saved model: raw PIL images -> embeddings and decisions."""
    try:
        predictor = Predictor.load()
    except OSError as err:  # weights not cached and no network
        pytest.skip(f"backbone weights unavailable: {err}")
    return predictor


@pytest.fixture(name="sample", scope="module")
def fixture_sample(val):
    """Balanced sample of validation images: positions in the split, raw images, labels."""
    meta = pd.read_csv(SPLITS_DIR / "val.csv")
    if not (RAW_DEFACTIFY_DIR / meta["file"].iloc[0]).exists():
        pytest.skip("raw images missing: dvc pull data/raw/defactify")
    rng = np.random.default_rng(0)
    idx = np.concatenate(
        [rng.choice(np.flatnonzero(val[1] == c), N_PER_CLASS, replace=False) for c in (0, 1)]
    )
    raws = []
    for f in meta["file"].iloc[idx]:
        with Image.open(RAW_DEFACTIFY_DIR / f) as im:
            raws.append(im.convert("RGB"))
    return idx, raws, val[1][idx]


def test_serving_path_reproduces_the_training_embeddings(predictor, sample, val):
    idx, raws, _ = sample
    np.testing.assert_allclose(predictor.embed(raws), val[0][idx], atol=1e-4)


def test_serving_path_reproduces_the_decisions_on_validation(bundle, predictor, sample, val):
    idx, raws, _ = sample
    expected = _scores(bundle, val[0][idx])
    scores = [p.score for p in predictor.predict_batch(raws)]
    np.testing.assert_allclose(scores, expected, atol=1e-4)


# Changes an image can undergo before it is uploaded (e.g. when shared on social media)
PERTURBATIONS = {
    "mirror": ImageOps.mirror,
    "jpeg_q75": lambda im: _jpeg(im, 75),
    "jpeg_q50": lambda im: _jpeg(im, 50),
    "brightness_+10%": lambda im: ImageEnhance.Brightness(im).enhance(1.1),
    "half_resolution": lambda im: im.resize((im.width // 2, im.height // 2)),
}


@pytest.mark.parametrize("name", PERTURBATIONS)
def test_decision_is_invariant_to_label_preserving_perturbations(predictor, sample, name):
    _, raws, _ = sample
    before = [p.label for p in predictor.predict_batch(raws)]
    after = [p.label for p in predictor.predict_batch([PERTURBATIONS[name](r) for r in raws])]
    agreement = np.mean(np.array(before) == np.array(after))
    assert agreement >= MIN_AGREEMENT, f"{name} changes {1 - agreement:.1%} of the decisions"
