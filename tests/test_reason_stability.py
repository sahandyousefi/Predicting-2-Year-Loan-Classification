import numpy as np
import pandas as pd
import pytest

from credit_risk.explain.reason_codes import ReasonCode
from credit_risk.explain.reason_stability import (
    agreement,
    agreement_by_gap,
    contribution_gap,
    jaccard,
    perturb,
    perturbation_stability,
    refit_stability,
)
from credit_risk.features.engineering import build_xy
from credit_risk.models.registry import build_model


def _rc(*codes):
    return [ReasonCode(c, c, 1.0) for c in codes]


def test_jaccard_edge_cases():
    assert jaccard([], []) == 1.0
    assert jaccard(["A"], []) == 0.0
    assert jaccard(["A", "B"], ["B", "C"]) == pytest.approx(1 / 3)


def test_agreement_distinguishes_order_and_membership():
    ref = [_rc("A", "B"), _rc("A", "B"), _rc("A", "B")]
    alt = [_rc("A", "B"), _rc("B", "A"), _rc("C")]
    rows = agreement(ref, alt)
    assert rows["exact_match"].tolist() == [True, False, False]
    assert rows["top1_match"].tolist() == [True, False, False]
    assert rows["jaccard"].tolist() == [1.0, 1.0, 0.0]


def test_agreement_requires_same_length():
    with pytest.raises(ValueError):
        agreement([_rc("A")], [])


def test_contribution_gap():
    grouped = pd.DataFrame({"A": [0.5, 0.2, -0.1], "B": [0.1, 0.2, -0.3]})
    assert contribution_gap(grouped).tolist() == pytest.approx([0.4, 0.0, 0.0])


def test_perturb_leaves_counts_and_age_unchanged(small_df):
    out = perturb(small_df, 0.1, np.random.default_rng(0))
    for col in ["age", "late_90", "open_credit", "dependents"]:
        assert out[col].equals(small_df[col])
    assert not out["monthly_inc"].equals(small_df["monthly_inc"])
    assert (out["monthly_inc"] >= 0).all()


def test_zero_noise_gives_full_agreement(credit_df):
    X, y = build_xy(credit_df)
    model = build_model("logistic").fit(X, y)
    summary, _ = perturbation_stability(
        model, credit_df.iloc[:100], X, noise=0.0, n_repeats=2
    )
    assert (summary[["top1_agreement", "exact_agreement"]] == 1.0).all().all()


def test_agreement_falls_with_noise(credit_df):
    X, y = build_xy(credit_df)
    model = build_model("logistic").fit(X, y)
    raw = credit_df.iloc[:200]
    small, by_app = perturbation_stability(model, raw, X, noise=0.02, n_repeats=3)
    large, _ = perturbation_stability(model, raw, X, noise=0.5, n_repeats=3)
    assert small["mean_jaccard"].mean() > large["mean_jaccard"].mean()
    assert small["top1_agreement"].mean() > 0.9
    table = agreement_by_gap(by_app)
    assert table["n"].sum() == len(raw)
    # Applicants with a clear leading reason keep it at least as often.
    assert table["top1_match"].iloc[-1] >= table["top1_match"].iloc[0]


def test_refit_stability(credit_df):
    X, y = build_xy(credit_df)

    def fit(Xt, yt):
        return build_model("logistic").fit(Xt, yt)

    summary, by_app = refit_stability(fit, X, y, X.iloc[:100], n_refits=3)
    assert len(summary) == 3 and len(by_app) == 100
    assert summary["mean_jaccard"].between(0, 1).all()
    assert summary["top1_agreement"].mean() > 0.7


def test_cli_reason_stability(capsys):
    from credit_risk.cli import main

    code = main(
        [
            "reason-stability",
            "--n",
            "800",
            "--repeats",
            "1",
            "--refits",
            "1",
            "--n-eval",
            "100",
            "--noise",
            "0.05",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "bootstrap refit" in out and "scorecard" in out
