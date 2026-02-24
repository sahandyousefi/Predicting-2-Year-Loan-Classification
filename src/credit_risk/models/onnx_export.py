"""ONNX export of the logistic and gradient boosting pipelines.

The exported graph takes the engineered features in ``FEATURE_COLUMNS``
order as one float32 tensor and returns the label and the class
probabilities, so it can be served by ONNX Runtime without Python or
scikit-learn. Supported models are the scaled logistic pipeline,
``HistGradientBoostingClassifier`` and, when ``onnxmltools`` is installed,
XGBoost and LightGBM. Requires the ``onnx`` extra.

Tree ensembles in the ``ai.onnx.ml`` domain compare float32 inputs with
float32 thresholds. The converter rounds each threshold down to the nearest
float32, which reproduces the model exactly on float32 inputs. scikit-learn
evaluates ``HistGradientBoostingClassifier`` in float64, and its quantile
bin edges can coincide with observed values, so an input that rounds up
across an edge takes the other branch. :func:`parity` therefore reports two
differences: against the model on float32-rounded inputs, which is the
export error and should be at rounding level, and against the model on the
original float64 inputs, which is the effect of the precision change and is
reported with the number of decisions that change at the cut-off.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk import __version__
from credit_risk.features.engineering import FEATURE_COLUMNS

TARGET_OPSET = {"": 17, "ai.onnx.ml": 3}
INPUT_NAME = "features"


def _register_gbm_converters() -> None:
    """Register the onnxmltools converters for XGBoost and LightGBM if present."""
    try:
        from onnxmltools.convert.lightgbm.operator_converters.LightGbm import (
            convert_lightgbm,
        )
        from onnxmltools.convert.xgboost.operator_converters.XGBoost import (
            convert_xgboost,
        )
        from skl2onnx import update_registered_converter
        from skl2onnx.common.shape_calculator import (
            calculate_linear_classifier_output_shapes,
        )
    except ImportError:
        return
    options = {"nocl": [True, False], "zipmap": [True, False, "columns"]}
    try:
        from xgboost import XGBClassifier

        update_registered_converter(
            XGBClassifier,
            "XGBoostXGBClassifier",
            calculate_linear_classifier_output_shapes,
            convert_xgboost,
            options=options,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        update_registered_converter(
            LGBMClassifier,
            "LightGbmLGBMClassifier",
            calculate_linear_classifier_output_shapes,
            convert_lightgbm,
            options=options,
        )
    except ImportError:
        pass


def _final_estimator(model: Any) -> Any:
    return model.steps[-1][1] if hasattr(model, "steps") else model


def supported(model: Any) -> bool:
    """Whether the model is one of the exportable types."""
    name = type(_final_estimator(model)).__name__
    return name in {
        "LogisticRegression",
        "HistGradientBoostingClassifier",
        "XGBClassifier",
        "LGBMClassifier",
    }


def _prepared(model: Any) -> Any:
    # The XGBoost converter accepts only positional feature names (f0, f1, ...).
    if type(_final_estimator(model)).__name__ != "XGBClassifier":
        return model
    model = copy.deepcopy(model)
    _final_estimator(model).get_booster().feature_names = None
    return model


def export_onnx(model: Any, features: list[str] | None = None) -> Any:
    """Convert a fitted model to an ONNX ``ModelProto``.

    Parameters
    ----------
    model
        Fitted pipeline or classifier of a supported type.
    features
        Input column order recorded in the model metadata; defaults to
        ``FEATURE_COLUMNS``.
    """
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    if not supported(model):
        raise TypeError(f"ONNX export does not support {type(model).__name__}")
    _register_gbm_converters()
    features = list(features or FEATURE_COLUMNS)
    onx = to_onnx(
        _prepared(model),
        initial_types=[(INPUT_NAME, FloatTensorType([None, len(features)]))],
        options={"zipmap": False},
        target_opset=TARGET_OPSET,
    )
    meta = {"features": ",".join(features), "package_version": __version__}
    for key, value in meta.items():
        prop = onx.metadata_props.add()
        prop.key, prop.value = key, value
    return onx


def save_onnx(model: Any, path: str | Path, features: list[str] | None = None) -> Path:
    """Export ``model`` and write it to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(export_onnx(model, features).SerializeToString())
    return path


class OnnxScorer:
    """PD scoring with ONNX Runtime, with the input columns checked by name."""

    def __init__(self, source: str | Path | bytes) -> None:
        import onnxruntime as ort

        data = source if isinstance(source, bytes) else Path(source).read_bytes()
        self.session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.features = meta.get("features", ",".join(FEATURE_COLUMNS)).split(",")
        self.package_version = meta.get("package_version")
        self._input = self.session.get_inputs()[0].name

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Class probabilities, shape ``(n, 2)``, as float64."""
        if isinstance(X, pd.DataFrame):
            missing = sorted(set(self.features) - set(X.columns))
            if missing:
                raise KeyError(f"missing input columns: {missing}")
            X = X[self.features].to_numpy()
        values = np.asarray(X, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(self.features):
            raise ValueError(f"expected {len(self.features)} columns")
        _, proba = self.session.run(None, {self._input: values})
        return np.asarray(proba, dtype=np.float64)


def parity(
    model: Any,
    scorer: OnnxScorer,
    X: pd.DataFrame,
    threshold: float | None = None,
    tol: float = 1e-5,
) -> dict[str, float]:
    """Differences between ONNX and the original model on the rows of ``X``.

    ``export_max_abs`` compares with the model on float32-rounded inputs and
    measures the conversion; ``precision_max_abs`` and
    ``precision_share_above_tol`` compare with the model on the original
    inputs. ``decision_changes`` counts rows on different sides of
    ``threshold``.
    """
    onnx_pd = scorer.predict_proba(X)[:, 1]
    rounded = X.astype(np.float32).astype(np.float64)
    ref32 = model.predict_proba(rounded)[:, 1]
    ref64 = model.predict_proba(X)[:, 1]
    diff64 = np.abs(onnx_pd - ref64)
    out = {
        "rows": float(len(X)),
        "export_max_abs": float(np.abs(onnx_pd - ref32).max()),
        "precision_max_abs": float(diff64.max()),
        "precision_share_above_tol": float((diff64 > tol).mean()),
    }
    if threshold is not None:
        flips = (onnx_pd >= threshold) != (ref64 >= threshold)
        out["decision_changes"] = float(flips.sum())
    return out


__all__ = [
    "INPUT_NAME",
    "OnnxScorer",
    "TARGET_OPSET",
    "export_onnx",
    "parity",
    "save_onnx",
    "supported",
]
