import json

import numpy as np
import pytest

pytest.importorskip("skl2onnx")
pytest.importorskip("onnxruntime")

from credit_risk.cli import main  # noqa: E402
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic  # noqa: E402
from credit_risk.features.engineering import FEATURE_COLUMNS, build_xy  # noqa: E402
from credit_risk.models.onnx_export import (  # noqa: E402
    OnnxScorer,
    export_onnx,
    parity,
    save_onnx,
    supported,
)
from credit_risk.models.persistence import save_bundle  # noqa: E402
from credit_risk.models.registry import build_model  # noqa: E402
from credit_risk.models.scorecard import Scorecard  # noqa: E402
from credit_risk.serving.app_logic import demo_bundle  # noqa: E402


@pytest.fixture(scope="module")
def data():
    X, y = build_xy(make_synthetic(SyntheticSpec(n=1500, seed=5)))
    return X.iloc[:1000], y.iloc[:1000], X.iloc[1000:]


def _check(name, data, **params):
    X, y, test = data
    model = build_model(name, **params).fit(X, y)
    scorer = OnnxScorer(export_onnx(model).SerializeToString())
    report = parity(model, scorer, test, threshold=0.3)
    assert report["export_max_abs"] < 1e-5
    return model, scorer, report


def test_logistic_parity(data):
    _, scorer, report = _check("logistic", data)
    assert report["precision_max_abs"] < 1e-5
    assert report["decision_changes"] == 0
    assert scorer.features == list(FEATURE_COLUMNS)


def test_hist_gbm_parity(data):
    _, _, report = _check("hist_gbm", data, max_iter=60)
    assert report["precision_share_above_tol"] < 0.02


@pytest.mark.parametrize("name", ["xgboost", "lightgbm"])
def test_gbm_library_parity(name, data):
    pytest.importorskip("onnxmltools")
    pytest.importorskip(name)
    _check(name, data, n_estimators=60)


def test_float32_rounding_is_the_only_difference(data):
    X, y, test = data
    model = build_model("hist_gbm", max_iter=60).fit(X, y)
    scorer = OnnxScorer(export_onnx(model).SerializeToString())
    rounded = test.astype(np.float32).astype(np.float64)
    expected = model.predict_proba(rounded)
    assert np.allclose(scorer.predict_proba(test), expected, atol=1e-5)


def test_scorer_checks_inputs(data):
    X, y, test = data
    model = build_model("logistic").fit(X, y)
    scorer = OnnxScorer(export_onnx(model).SerializeToString())
    shuffled = test[list(reversed(FEATURE_COLUMNS))]
    assert np.allclose(scorer.predict_proba(shuffled), scorer.predict_proba(test))
    with pytest.raises(KeyError, match="missing"):
        scorer.predict_proba(test.drop(columns=[FEATURE_COLUMNS[0]]))
    with pytest.raises(ValueError):
        scorer.predict_proba(test.to_numpy()[:, :3])


def test_unsupported_model_is_refused(data):
    assert not supported(Scorecard())
    with pytest.raises(TypeError, match="does not support"):
        export_onnx(Scorecard())


def test_save_and_cli(tmp_path, data, capsys):
    X, y, _ = data
    model = build_model("logistic").fit(X, y)
    path = save_onnx(model, tmp_path / "nested" / "model.onnx")
    assert OnnxScorer(path).package_version
    bundle = save_bundle(demo_bundle(n=1200), tmp_path / "model.joblib")
    out = tmp_path / "model.onnx"
    assert main(["export-onnx", str(bundle), str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["export_max_abs"] < 1e-5 and out.exists()
