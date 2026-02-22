from __future__ import annotations

import inspect
from typing import Any

from sklearn.linear_model import LogisticRegression

# scikit-learn 1.8 deprecated ``penalty`` and a later release removed it.
_PENALTY = inspect.signature(LogisticRegression).parameters.get("penalty")
_PENALTY_DEPRECATED = _PENALTY is None or _PENALTY.default == "deprecated"
# scikit-learn 1.10 replaced the inverse strength ``C`` by ``alpha = 1 / C``.
_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def logistic_regression(C: float = 1.0, **kwargs: Any) -> LogisticRegression:
    """``LogisticRegression`` with inverse regularization strength ``C``.

    Passes ``alpha = 1 / C`` to versions that replaced ``C``, so callers use
    one parameterization and no deprecation warning is raised.
    """
    if C <= 0:
        raise ValueError("C must be positive")
    if _HAS_ALPHA:
        return LogisticRegression(alpha=1.0 / C, **kwargs)
    return LogisticRegression(C=C, **kwargs)


def make_logistic(
    C: float = 1.0,
    l1_ratio: float = 0.0,
    class_weight: str | dict | None = "balanced",
    max_iter: int = 2000,
    random_state: int | None = None,
) -> LogisticRegression:
    """Build a logistic regression that works across scikit-learn versions.

    scikit-learn 1.8 deprecated ``penalty`` in favour of ``l1_ratio`` alone,
    and later versions no longer accept it. Older versions only read
    ``l1_ratio`` with the elastic-net penalty.

    Parameters
    ----------
    C : float
        Inverse regularization strength.
    l1_ratio : float
        Share of L1 in the penalty: 0 is ridge, 1 is lasso.
    class_weight : str, dict or None
        Passed to ``LogisticRegression``.
    max_iter : int
        Maximum solver iterations.
    random_state : int or None
        Seed for solvers that shuffle.
    """
    if not 0.0 <= l1_ratio <= 1.0:
        raise ValueError("l1_ratio must be in [0, 1]")

    kwargs: dict[str, Any] = dict(
        C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state
    )
    if _HAS_ALPHA:
        # The same release deprecated liblinear and added newton-cd for L1.
        solver = "newton-cd" if l1_ratio > 0 else "lbfgs"
        return logistic_regression(l1_ratio=l1_ratio, solver=solver, **kwargs)
    if _PENALTY_DEPRECATED:
        solver = "saga" if 0.0 < l1_ratio < 1.0 else "liblinear"
        return logistic_regression(l1_ratio=l1_ratio, solver=solver, **kwargs)

    if l1_ratio == 0.0:
        return logistic_regression(penalty="l2", solver="liblinear", **kwargs)
    if l1_ratio == 1.0:
        return logistic_regression(penalty="l1", solver="liblinear", **kwargs)
    return logistic_regression(
        penalty="elasticnet", l1_ratio=l1_ratio, solver="saga", **kwargs
    )
