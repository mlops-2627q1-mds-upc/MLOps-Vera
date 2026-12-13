"""Tests of the drift service on a synthetic reference: Gaussian features and uniform scores."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

import drift_service as ds

N_FEATURES, N_COMPONENTS = 16, 4


def _reference(path=None, window=40, check_every=10) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    reference = {
        "pca_mean": np.zeros(N_FEATURES, np.float32),
        "pca_components": np.eye(N_COMPONENTS, N_FEATURES, dtype=np.float32),
        "x_ref": rng.normal(size=(500, N_COMPONENTS)).astype(np.float32),
        "score_ref": rng.uniform(size=500).astype(np.float32),
        "threshold": np.float32(0.5),
        "window": np.int64(window),
        "check_every": np.int64(check_every),
        "p_val": np.float32(0.05),
    }
    if path is not None:
        np.savez(path, **reference)
    return reference


def _monitor(**kwargs) -> ds.DriftMonitor:
    reference = _reference(**kwargs)
    return ds.DriftMonitor(reference, ds.settings_from(reference))


def _fill(monitor: ds.DriftMonitor, n: int, shift: float = 0.0, scores=None, seed: int = 1):
    """Add `n` predictions whose features are shifted by `shift`; return the last check."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(size=n) if scores is None else scores
    last = None
    for i in range(n):
        features = rng.normal(size=N_FEATURES) + shift
        last = monitor.add(features.tolist(), float(scores[i])) or last
    return last


def test_checks_only_a_full_window_every_check_every_predictions():
    monitor = _monitor(window=40, check_every=10)
    checks = [monitor.add([0.0] * N_FEATURES, 0.5) is not None for _ in range(60)]
    assert [i + 1 for i, checked in enumerate(checks) if checked] == [40, 50, 60]
    assert len(monitor.scores) == 40  # only the last `window` predictions are kept


def test_no_drift_on_images_like_the_reference():
    check = _fill(_monitor(), 40)
    assert not check["features"]["drift"]
    assert not check["scores"]["drift"]
    assert check["features"]["threshold"] == pytest.approx(0.05 / N_COMPONENTS)


def test_shifted_features_are_drift():
    check = _fill(_monitor(), 40, shift=1.5)
    assert check["features"]["drift"]
    assert check["features"]["drifted_components"] == N_COMPONENTS
    assert ds.DETECTED.labels("features")._value.get() == 1  # pylint: disable=protected-access


def test_different_scores_are_prediction_drift():
    check = _fill(_monitor(), 40, scores=np.full(40, 0.99))
    assert check["scores"]["drift"]
    assert not check["features"]["drift"]
    assert check["ai_share"] == 1.0


def test_environment_overrides_the_settings_of_the_reference(monkeypatch):
    monkeypatch.setenv("DRIFT_WINDOW", "7")
    monkeypatch.setenv("DRIFT_P_VAL", "0.01")
    settings = ds.settings_from(_reference())
    assert (settings.window, settings.check_every, settings.p_val) == (7, 10, 0.01)


@pytest.fixture(name="client")
def fixture_client(tmp_path, monkeypatch):
    path = tmp_path / "reference.npz"
    _reference(path, window=20, check_every=20)
    monkeypatch.setenv("DRIFT_REFERENCE", str(path))
    with TestClient(ds.app) as client:
        yield client


def test_api_receives_predictions_and_reports_the_last_check(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/status").json()["last_check"] is None
    rng = np.random.default_rng(2)
    answers = [
        client.post(
            "/observations",
            json={"features": rng.normal(size=N_FEATURES).tolist(), "score": 0.3},
        ).json()
        for _ in range(20)
    ]
    assert answers[-1] == {"checked": True}
    status = client.get("/status").json()
    assert status["window"] == 20
    assert set(status["last_check"]) >= {"features", "scores", "ai_share"}
    metrics = client.get("/metrics").text
    assert 'vera_drift_detected{test="features"}' in metrics
    assert "vera_drift_checks_total" in metrics


@pytest.mark.parametrize(
    "body",
    [{"features": [0.0] * 3, "score": 0.5}, {"features": [0.0] * N_FEATURES, "score": 1.5}],
)
def test_invalid_observations_are_refused(client, body):
    assert client.post("/observations", json=body).status_code == 422
