import re

import pytest

pytest.importorskip("matplotlib")

from credit_risk.cli import main
from credit_risk.config import CostConfig, load_config
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.models.persistence import load_bundle
from credit_risk.models.train import run
from credit_risk.reporting.html_report import build_report, score_holdout


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    data = out / "data.csv"
    make_synthetic(SyntheticSpec(n=1200, base_rate=0.3, seed=5)).to_csv(
        data, index=False
    )
    report = run(str(data), str(out), config=load_config())
    return out, report


def test_train_writes_holdout(trained):
    import pandas as pd

    out, _ = trained
    holdout = pd.read_csv(out / "holdout.csv")
    assert len(holdout) == 240
    assert "dlq_2yrs" in holdout.columns


def test_holdout_scores_match_training_report(trained):
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    out, report = trained
    _, y, p = score_holdout(
        load_bundle(out / "model.joblib"), pd.read_csv(out / "holdout.csv")
    )
    auc = report["test_default_threshold"]["roc_auc"]
    assert roc_auc_score(y, p) == pytest.approx(auc, abs=1e-4)


def test_report_sections_and_figures(trained):
    import pandas as pd

    out, report = trained
    text = build_report(
        load_bundle(out / "model.joblib"),
        pd.read_csv(out / "holdout.csv"),
        CostConfig(),
        run_info=report,
        n_boot=50,
        note="Synthetic data",
    )
    for title in [
        "Run",
        "Discrimination",
        "Calibration",
        "Decision",
        "Fairness",
        "Stability",
    ]:
        assert f"<h2>{title}</h2>" in text
    assert len(re.findall(r'src="data:image/png;base64,', text)) == 5
    assert report["fingerprint"]["data_hash"] in text
    assert "Synthetic data" in text
    assert text.startswith("<!doctype html>")


def test_report_requires_labels(trained):
    import pandas as pd

    out, _ = trained
    holdout = pd.read_csv(out / "holdout.csv").drop(columns=["dlq_2yrs"])
    with pytest.raises(ValueError, match="dlq_2yrs"):
        build_report(load_bundle(out / "model.joblib"), holdout, CostConfig())


def test_report_command(trained, capsys):
    out, _ = trained
    target = out / "report.html"
    code = main(
        [
            "report",
            "--model",
            str(out / "model.joblib"),
            "--data",
            str(out / "holdout.csv"),
            "--n-boot",
            "20",
            "--output",
            str(target),
        ]
    )
    assert code == 0
    assert "config hash" in target.read_text()
    assert str(target) in capsys.readouterr().out
