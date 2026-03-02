"""Every command line entry point run once on a small synthetic sample.

Each case gives the arguments after the command name, split on whitespace.
Placeholders in braces are paths created by :func:`prepare`. The cases keep
sample sizes, repeats and bootstrap draws small; they check that a command
runs end to end and exits with status 0, not the quality of its result.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest

from credit_risk.cli import build_parser, main

CASES: dict[str, str] = {
    "synthesize": "{tmp}/synth.csv --n 200",
    "validate": "{data}",
    "train": "--data {data} --output-dir {tmp}/train",
    "compare": "--data {data} --output-dir {tmp}/compare --models logistic scorecard",
    "emp": "--data {data} --output-dir {tmp}/emp --models logistic --n-boot 20",
    "h-measure": "--n 1500 --models logistic --n-boot 10 --output-dir {tmp}/h_measure",
    "low-default": (
        "--accounts 300 200 --defaults 0 2 --true-pds 0.002 0.01 --n-sim 50 "
        "--output-dir {tmp}/low_default"
    ),
    "label-noise": "--n 1500 --rates 0 0.1 --repeats 1 --output-dir {tmp}/label_noise",
    "multiplicity": (
        "--n 1500 --epsilons 0 0.01 --resamples 2 --output-dir {tmp}/multiplicity"
    ),
    "selection-stability": (
        "--n 1500 --C 0.02 0.1 --n-boot 5 --output-dir {tmp}/selection"
    ),
    "learning-curve": (
        "--n 3000 --sizes 250 500 1000 2000 --repeats 2 --output-dir "
        "{tmp}/learning_curve"
    ),
    "temporal-cv": (
        "--n-per-vintage 200 --n-vintages 6 --n-future 1 --min-train 3 --models "
        "logistic --half-lives none 2 --repeats 1 --output-dir {tmp}/temporal_cv"
    ),
    "cost-sensitive": (
        "--n 3000 --models logistic --n-boot 20 --output-dir {tmp}/cost_sensitive"
    ),
    "off-policy": (
        "--n-log 2000 --n-population 5000 --explore 0 0.5 --repeats 3 "
        "--output-dir {tmp}/off_policy"
    ),
    "missing-data": (
        "--n 1500 --columns rev_util --repeats 1 --output-dir {tmp}/missing"
    ),
    "interactions": "--n 1500 --n-points 15 --n-null 3 --output-dir {tmp}/interactions",
    "pd-attribution": "{data} {current} --model {model} --n-pairs 2000",
    "expected-performance": (
        "{current} --model {model} --reference {holdout} "
        "--output-dir {tmp}/expected_performance"
    ),
    "gam": "--data {data} --output-dir {tmp}/gam --models scorecard gam",
    "drift": "{data} {current}",
    "adversarial": "{data} {current} --folds 2",
    "score": "{current} {tmp}/scored.csv --model {model}",
    "challenge": "{current} --champion {model} --challenger {challenger} --n-boot 50",
    "text-ablation": (
        "--n 800 --signals 1.0 --learners logistic --dims 8 --folds 2 --repeats 1"
    ),
    "oot": "{data} --cutoff 2020-07 --output-dir {tmp}/oot",
    "conformal": "{current} --model {model} --alpha 0.1",
    "reject-inference": "--n 3000",
    "survival": "--n 2000 --horizons 12 24",
    "competing-risks": (
        "--n 1500 --prepay 0.4 --repeats 1 --output-dir {tmp}/competing_risks"
    ),
    "term-structure": "--n 1000 --max-months 36",
    "ecl": "--n 500 --n-history 1500",
    "lgd": "--years 6 --obligors 500",
    "moc": "--years 8 --obligors 800 --n 800 --study-years 40",
    "calibration-select": "--n 3000",
    "multicalibration": (
        "--n 3000 --interactions 2 --repeats 1 --output-dir {tmp}/multicalibration"
    ),
    "reason-stability": (
        "--n 1500 --models logistic --noise 0.05 --repeats 1 --refits 2 --n-eval 100"
    ),
    "fairness-mitigation": "--n 3000",
    "pricing": (
        "--selection 1 --n 1000 --n-test 3000 --repeats 1 --output-dir {tmp}/pricing"
    ),
    "proxy-disparity": "--n 1000 --repeats 2 --output-dir {tmp}/proxy_disparity",
    "followup": "",
    "policy-diff": "",
    "policy-qa": "",
    "claim-filter": "--alpha 0.1 --sizes 50 --n-test 100 --repeats 3",
    "context-study": "--k 3",
    "canary": "study --n 20 --before 5 --repeats 2",
    "affordability": "--n-train 20 --n-test 20 --output {tmp}/affordability.csv",
    "readability": "--output {tmp}/readability.csv",
    "text-fairness": "--n 4 --responder biased --output-dir {tmp}/text_fairness",
    "assistant": "--n-cases 10 --audit-log {tmp}/audit.jsonl",
    "retrieval-eval": "--n-boot 50",
    "chunking-study": "--n-boot 50",
    "injection-mutations": "",
    "indirect-injection": "--n 50 --show-misses",
    "policy-manifest": "",
    "notice-attacks": "",
    "self-consistency": "--k 3 --repeats 1",
    "judge-eval": "",
    "judge-ppi": "--n-reviewed 50 --n-total 300 --repeats 10",
    "prompt-power": "--gains 0 0.1 --n-cases 200 --repeats 200",
    "prompt-regression": "",
    "complaints": "--n-train 200 --n-test 100 --n-boot 50",
    "notice-es": "",
    "noise-robustness": "--rates 0 0.1 --kinds typo --n 50 --repeats 2",
    "shadow-report": "{shadow_log}",
    "draft-card": "{metrics} --output {tmp}/card.md",
    "commentary": "{data} {current} --model {model}",
    "llm-budget": "--passes 1",
    "extract-eval": "--n 50",
    "demo-selection": "--n 30 --pool 30 --shots 2",
    "pii-eval": "--n 50",
    "confidence": "--n 60 --runs 3 --output-dir {tmp}/confidence",
    "cascade": "--n 60 --batch 60 --output-dir {tmp}/cascade",
    "selective-extract": "--n 60 --runs 2",
    "consistency": "--n 100",
    "prompt-report": "",
    "repair-stats": "",
    "benchmark": (
        "--model {model} --requests 10 --batch-sizes 10 --rows 100 --repeats 1 "
        "--output-dir {tmp}/benchmark"
    ),
    "verify-bundle": "{model}",
    "inventory": "{model} --metrics {metrics} --output {tmp}/inv.yaml",
    "export-onnx": "{model} {tmp}/model.onnx --data {current}",
    "sign-bundle": "{challenger}",
    "generate-key": "",
    "registry": "register {model} --root {tmp}/registry",
    "monitor": (
        "{data} {current} --model {model} --output-dir {tmp}/monitor --fail-on none"
    ),
    "report": "--model {model} --data {holdout} --n-boot 20 --output {tmp}/report.html",
    "checklist": (
        "--model {model} --data {data} --holdout {holdout} --output-dir {tmp}/checklist"
    ),
    "leakage-audit": "--data {data}",
    "collinearity": "--data {data}",
    "power": "",
    "segmentation": "--n 3000 --heterogeneity 1 --output-dir {tmp}/segmentation",
    "rating-stability": (
        "--n 4000 --months 8 --window 4 --step 2 --panel-months 2 --output-dir "
        "{tmp}/rating"
    ),
    "surrogate": "--n 2000 --depths 2 3 --output-dir {tmp}/surrogate",
    "sequential": (
        "--n 2000 --horizon 30 --tilts 0 0.1 --odds-ratios 1 1.25 --n-sim 10 "
        "--output-dir {tmp}/sequential"
    ),
    "api-contract": "",
    "reproduce": "--data {data} --runs 2",
}
# Commands that need an optional extra not installed in every environment.
EXTRAS = {"export-onnx": "skl2onnx", "report": "matplotlib"}


def subcommands() -> list[str]:
    parser = build_parser()
    action = next(
        a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
    )
    return list(action.choices)


def prepare(root: Path) -> dict[str, str]:
    """Data, a trained bundle and the files the commands read."""
    data, current = root / "data.csv", root / "current.csv"
    main(["synthesize", str(data), "--n", "800", "--base-rate", "0.2"])
    main(
        ["synthesize", str(current), "--n", "600", "--base-rate", "0.2", "--seed", "1"]
    )
    train = root / "model"
    main(["train", "--data", str(data), "--output-dir", str(train)])
    challenger = root / "challenger.joblib"
    shutil.copy(train / "model.joblib", challenger)
    shutil.copy(train / "model.joblib.manifest.json", f"{challenger}.manifest.json")
    shadow = root / "shadow.jsonl"
    record = {
        "request_id": "r1",
        "timestamp": "2026-01-01T00:00:00",
        "champion_id": "a",
        "challenger_id": "b",
        "champion_pd": 0.1,
        "challenger_pd": 0.2,
        "champion_decision": "approve",
        "challenger_decision": "decline",
        "error": None,
    }
    shadow.write_text(
        "\n".join(json.dumps({**record, "request_id": f"r{i}"}) for i in range(5))
    )
    return {
        "tmp": str(root),
        "data": str(data),
        "current": str(current),
        "model": str(train / "model.joblib"),
        "holdout": str(train / "holdout.csv"),
        "metrics": str(train / "metrics.json"),
        "challenger": str(challenger),
        "shadow_log": str(shadow),
    }


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    return prepare(tmp_path_factory.mktemp("cli"))


def test_every_command_has_a_case():
    assert sorted(CASES) == sorted(subcommands())


@pytest.mark.parametrize("command", sorted(CASES))
def test_command_runs(command, paths, monkeypatch, capsys):
    if command in EXTRAS:
        pytest.importorskip(EXTRAS[command])
    monkeypatch.chdir(paths["tmp"])
    if command == "sign-bundle":
        from credit_risk.models.persistence import KEY_ENV, new_signing_key

        monkeypatch.setenv(KEY_ENV, new_signing_key())
    argv = [arg.format(**paths) for arg in CASES[command].split()]
    assert main([command, *argv]) == 0
    capsys.readouterr()
