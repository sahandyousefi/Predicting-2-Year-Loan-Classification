"""Global surrogate trees for a gradient boosting model.

A shallow regression tree is fitted to the log-odds of the boosted model on
the training sample (Craven and Shavlik, 1996). The tree is a readable
summary of what the model does only to the extent that it reproduces the
model, so fidelity is measured on held-out data:

* :math:`R^2` of the surrogate log-odds against the model log-odds;
* Spearman correlation of the two scores, which ignores the scale;
* agreement of approve and decline decisions at a common PD cut-off, with
  Cohen's kappa;
* the AUC of each on the observed outcomes, which shows how much of the
  model's discrimination the tree keeps.

Fidelity is reported as a function of depth, so that the depth of the tree
shown to reviewers is a stated choice with a known cost.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeRegressor


def model_log_odds(model, X: pd.DataFrame) -> np.ndarray:
    """Log-odds of the positive class, clipped away from 0 and 1."""
    p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return logit(p)


def fit_surrogate(
    X: pd.DataFrame,
    teacher_log_odds: np.ndarray,
    max_depth: int,
    min_samples_leaf: int = 50,
    seed: int = 0,
) -> DecisionTreeRegressor:
    """Regression tree for the teacher log-odds."""
    tree = DecisionTreeRegressor(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=seed
    )
    return tree.fit(X, teacher_log_odds)


def fidelity(
    teacher: np.ndarray,
    surrogate: np.ndarray,
    y: np.ndarray,
    cutoff: float,
) -> dict[str, float]:
    """Agreement of surrogate and teacher log-odds on one sample.

    ``cutoff`` is a PD; borrowers above it are declined by either model.
    """
    decline_t = expit(teacher) > cutoff
    decline_s = expit(surrogate) > cutoff
    rho, _ = spearmanr(teacher, surrogate)
    return {
        "r2": float(r2_score(teacher, surrogate)),
        "spearman": float(rho),
        "agreement": float(np.mean(decline_t == decline_s)),
        "kappa": float(cohen_kappa_score(decline_t, decline_s)),
        "auc_teacher": float(roc_auc_score(y, teacher)),
        "auc_surrogate": float(roc_auc_score(y, surrogate)),
    }


def fidelity_by_depth(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test,
    depths: Sequence[int] = (1, 2, 3, 4, 5, 6, 8),
    approval_rate: float = 0.7,
    min_samples_leaf: int = 50,
    seed: int = 0,
) -> pd.DataFrame:
    """Held-out fidelity of surrogate trees of increasing depth.

    The cut-off is the PD at which the teacher approves ``approval_rate`` of
    the training sample, applied unchanged to both models on the test
    sample.
    """
    if not 0 < approval_rate < 1:
        raise ValueError("approval_rate must be in (0, 1)")
    t_train = model_log_odds(model, X_train)
    t_test = model_log_odds(model, X_test)
    cutoff = float(expit(np.quantile(t_train, approval_rate)))
    y = np.asarray(y_test, dtype=int)
    rows = []
    for depth in depths:
        tree = fit_surrogate(X_train, t_train, depth, min_samples_leaf, seed)
        rows.append(
            {
                "depth": depth,
                "leaves": int(tree.get_n_leaves()),
                "r2_train": float(r2_score(t_train, tree.predict(X_train))),
                **fidelity(t_test, tree.predict(X_test), y, cutoff),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["cutoff"] = cutoff
    return out


def _format_bounds(bounds: dict[str, tuple[float, float]]) -> str:
    parts = []
    for name, (lo, hi) in bounds.items():
        if np.isfinite(lo) and np.isfinite(hi):
            parts.append(f"{lo:.4g} < {name} <= {hi:.4g}")
        elif np.isfinite(hi):
            parts.append(f"{name} <= {hi:.4g}")
        else:
            parts.append(f"{name} > {lo:.4g}")
    return " and ".join(parts) or "all borrowers"


def leaf_rules(
    tree: DecisionTreeRegressor, feature_names: Sequence[str]
) -> pd.DataFrame:
    """One row per leaf with its conditions, size and PD, riskiest first.

    Repeated splits on a feature are merged into one interval. The PD is the
    inverse logit of the mean teacher log-odds in the leaf.
    """
    t = tree.tree_
    rows = []

    def walk(node: int, bounds: dict[str, tuple[float, float]]) -> None:
        if t.children_left[node] == t.children_right[node]:
            value = float(t.value[node][0][0])
            rows.append(
                {
                    "rule": _format_bounds(bounds),
                    "n_train": int(t.n_node_samples[node]),
                    "log_odds": value,
                    "pd": float(expit(value)),
                }
            )
            return
        name = feature_names[t.feature[node]]
        thr = float(t.threshold[node])
        lo, hi = bounds.get(name, (-np.inf, np.inf))
        walk(t.children_left[node], {**bounds, name: (lo, min(hi, thr))})
        walk(t.children_right[node], {**bounds, name: (max(lo, thr), hi)})

    walk(0, {})
    return pd.DataFrame(rows).sort_values("pd", ascending=False, ignore_index=True)
