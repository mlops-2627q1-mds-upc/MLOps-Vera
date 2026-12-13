"""Tests of the DVC stage `drift_reference` and of the test traffic, on synthetic data."""

import json

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from mlops_vera.config import load_params
from mlops_vera.modeling.train import build_model, with_threshold
from mlops_vera.monitoring import reference, traffic

DIM = 16
PARAMS = load_params("drift") | {"n_components": 4, "window": 40, "n_false_alarm_windows": 50}


def test_one_per_caption_keeps_one_image_of_every_caption():
    captions = np.array(["a", "b", "a", "c", "b", "a"])
    idx = reference.one_per_caption(captions, np.random.default_rng(0))
    assert sorted(captions[idx]) == ["a", "b", "c"]
    assert list(idx) == sorted(idx)


def test_drifts_flags_a_shifted_window_only():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(500, 3))
    assert not reference.drifts(rng.normal(size=(100, 3)), ref, 0.05)
    assert reference.drifts(rng.normal(size=(100, 3)) + [0, 0, 1], ref, 0.05)


def _write_split(root, split: str, n_captions: int, rng: np.random.Generator) -> None:
    """Embeddings and split CSV of `n_captions` captions with 3 images each (1 real, 2 AI)."""
    captions = np.repeat([f"{split} caption {i}" for i in range(n_captions)], 3)
    y = np.tile([0, 1, 1], n_captions)
    X = (rng.normal(size=(len(y), DIM)) + y[:, None]).astype(np.float32)
    image_id = np.array([f"{split}-{i}" for i in range(len(y))])
    np.savez(root / "emb" / f"{split}.npz", X=X, y=y, generator=y, image_id=image_id)
    pd.DataFrame({"image_id": image_id, "caption": captions}).to_csv(
        root / "splits" / f"{split}.csv", index=False
    )


@pytest.fixture(name="stage_inputs")
def fixture_stage_inputs(tmp_path):
    rng = np.random.default_rng(0)
    for folder in ("emb", "splits"):
        (tmp_path / folder).mkdir()
    for split, n in (("train", 120), ("val", 40), ("test", 40)):
        _write_split(tmp_path, split, n, rng)
    with np.load(tmp_path / "emb" / "train.npz") as d:
        model = build_model(load_params("train")).fit(d["X"], d["y"])
        classifier = with_threshold(model, 0.5, d["X"], d["y"])
    joblib.dump({"model": classifier, "threshold": 0.5}, tmp_path / "classifier.joblib")
    return tmp_path


def test_stage_writes_the_reference_and_its_false_alarm_rate(stage_inputs, monkeypatch):
    monkeypatch.setattr(reference, "load_params", lambda section: PARAMS)
    out, metrics = stage_inputs / "drift_reference.npz", stage_inputs / "drift.json"
    reference.main(
        embeddings_dir=stage_inputs / "emb",
        splits_dir=stage_inputs / "splits",
        model_path=stage_inputs / "classifier.joblib",
        output_path=out,
        metrics_path=metrics,
    )

    with np.load(out, allow_pickle=False) as ref:
        assert np.shape(ref["pca_components"]) == (4, DIM)
        assert np.shape(ref["x_ref"]) == (120, 4)  # one image per train caption
        assert np.shape(ref["score_ref"]) == (120,)  # every validation image
        assert (int(ref["window"]), int(ref["check_every"])) == (40, PARAMS["check_every"])
        assert float(ref["threshold"]) == 0.5
    result = json.loads(metrics.read_text())
    assert result["n_reference_features"] == 120
    # Held-out windows come from the same distribution: the check should rarely flag them
    assert result["false_alarm_rate_features"] <= 0.2
    assert result["false_alarm_rate_scores"] <= 0.2
    assert 0 < result["explained_variance"] <= 1


# ------------------------------------------------------------------ test traffic


@pytest.mark.parametrize("shift", list(traffic.Shift))
def test_shifts_keep_an_rgb_image_of_the_same_size(shift):
    pixels = np.random.default_rng(1).integers(0, 256, (40, 48, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)  # noise: every edit changes it
    changed = traffic.apply(shift, image, np.random.default_rng(0))
    assert (changed.mode, changed.size) == ("RGB", (48, 40))
    assert (changed.tobytes() == image.tobytes()) == (shift is traffic.Shift.NONE)


def test_traffic_sends_one_image_per_held_out_caption(tmp_path, monkeypatch):
    (tmp_path / "images").mkdir()
    for split in ("val", "test"):
        files = [f"images/{split}-{i}.jpg" for i in range(4)]
        captions = [f"{split} a", f"{split} a", f"{split} b", f"{split} b"]
        pd.DataFrame({"file": files, "caption": captions}).to_csv(
            tmp_path / f"{split}.csv", index=False
        )
        for file in files:
            Image.new("RGB", (32, 32)).save(tmp_path / file)
    sent = []

    def fake_send(url, data):
        sent.append((url, data[:3]))
        return (200, {"label": "real"}) if len(sent) % 2 else (415, {"detail": "no"})

    monkeypatch.setattr(traffic, "send", fake_send)
    traffic.main(
        url="http://api", n=6, shift=traffic.Shift.BLUR, splits_dir=tmp_path, images_dir=tmp_path
    )

    assert len(sent) == 6
    assert all(url == "http://api/predict" and data == b"\xff\xd8\xff" for url, data in sent)
    paths = traffic.held_out_images(tmp_path, tmp_path, np.random.default_rng(0))
    assert len(paths) == 4  # 2 captions per split


def test_send_returns_the_status_and_the_answer_of_errors_too(monkeypatch):
    class Answer:  # pylint: disable=too-few-public-methods
        """Answer of urlopen, as a context manager."""

        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            """The body: json.load reads it whole."""
            return b'{"label": "real"}'

    monkeypatch.setattr(traffic.urllib.request, "urlopen", lambda request, timeout: Answer())
    assert traffic.send("http://api/predict", b"jpeg") == (200, {"label": "real"})
