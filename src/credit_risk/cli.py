from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence

from credit_risk.cli_help import add_missing_help
from credit_risk.config import load_config


def _train(args: argparse.Namespace) -> int:
    from credit_risk.models.train import run

    cfg = load_config(args.config)
    report = run(args.data, args.output_dir, config=cfg)
    print(json.dumps(report, indent=2))
    return 0


def _validate(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.data.schema import validate_frame

    df = pd.read_csv(args.data)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    report = validate_frame(df, require_target=not args.no_target)
    for line in report.errors:
        print(f"ERROR   {line}")
    for line in report.warnings:
        print(f"WARNING {line}")
    print(
        f"{len(df)} rows, {len(report.errors)} errors, {len(report.warnings)} warnings"
    )
    return 0 if report.ok else 1


def _leakage_audit(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import TARGET
    from credit_risk.validation.leakage import audit_leakage

    cfg = load_config(args.config)
    audit = audit_leakage(
        load_dataset(args.data or cfg.data.path),
        TARGET,
        test_size=cfg.data.test_size,
        seed=cfg.data.random_state,
        auc_threshold=args.auc_threshold,
        tolerance=args.tolerance,
    )
    text = audit.to_markdown()
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text)
    print(text)
    return 1 if args.fail_on_finding and not audit.ok else 0


def _collinearity(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.features.engineering import build_xy
    from credit_risk.validation.collinearity import audit_collinearity

    cfg = load_config(args.config)
    X, y = build_xy(load_dataset(args.data or cfg.data.path))
    audit = audit_collinearity(
        X, y, vif_threshold=args.vif_threshold, corr_threshold=args.corr_threshold
    )
    text = audit.to_markdown()
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text)
    print(text)
    return 1 if args.fail_on_finding and not audit.ok else 0


def _api_contract(args: argparse.Namespace) -> int:
    from credit_risk.serving.contract import (
        breaking_changes,
        current_contract,
        load_contract,
        parse_version,
        stored_versions,
        write_contract,
    )
    from credit_risk.serving.schemas import API_SCHEMA_VERSION

    if args.write:
        print(f"wrote {write_contract()}")
        return 0
    current = current_contract()
    major = parse_version(API_SCHEMA_VERSION)[0]
    failed = False
    for version in stored_versions():
        stored = load_contract(version)
        if version == API_SCHEMA_VERSION:
            same = stored == json.loads(json.dumps(current))
            status = "matches" if same else "differs, bump the version"
            failed |= not same
        elif parse_version(version)[0] == major:
            issues = breaking_changes(stored, current)
            status = "compatible" if not issues else "; ".join(issues)
            failed |= bool(issues)
        else:
            status = "other major version, not checked"
        print(f"v{version}: {status}")
    if API_SCHEMA_VERSION not in stored_versions():
        print(f"v{API_SCHEMA_VERSION}: not stored, run with --write")
        failed = True
    return 1 if failed else 0


def _reproduce(args: argparse.Namespace) -> int:
    from credit_risk.validation.reproducibility import check_reproducibility

    cfg = load_config(args.config)
    result = check_reproducibility(
        args.data or cfg.data.path,
        model=args.model,
        seed=cfg.data.random_state if args.seed is None else args.seed,
        n_runs=args.runs,
        atol=args.atol,
        test_size=cfg.data.test_size,
    )
    text = result.to_markdown()
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text)
    print(text)
    return 0 if result.passed else 1


def _synthesize(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic

    df = make_synthetic(
        SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
    )
    from pathlib import Path

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"wrote {len(df)} rows to {args.output}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import (
        compare_models,
        compare_models_with_intervals,
        to_markdown,
    )
    from credit_risk.features.engineering import build_xy

    cfg = load_config(args.config)
    X, y = build_xy(load_dataset(args.data or cfg.data.path))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=cfg.data.test_size,
        stratify=y,
        random_state=cfg.data.random_state,
    )
    out = Path(args.output_dir or cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.n_boot > 0:
        table, intervals = compare_models_with_intervals(
            args.models,
            X_tr,
            y_tr,
            X_te,
            y_te,
            cfg.cost,
            monotone=args.monotone,
            n_boot=args.n_boot,
            seed=cfg.data.random_state,
        )
        intervals.to_csv(out / "model_comparison_ci.csv", index=False)
        print(to_markdown(intervals.round(4)) + "\n")
    else:
        table = compare_models(
            args.models, X_tr, y_tr, X_te, y_te, cfg.cost, monotone=args.monotone
        )
    table.to_csv(out / "model_comparison.csv", index=False)
    (out / "model_comparison.md").write_text(to_markdown(table) + "\n")
    print(to_markdown(table))
    return 0


def _gam(args: argparse.Namespace) -> int:
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import compare_models, to_markdown
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import build_model

    cfg = load_config(args.config)
    X, y = build_xy(load_dataset(args.data or cfg.data.path))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=cfg.data.test_size,
        stratify=y,
        random_state=cfg.data.random_state,
    )
    gam = build_model("gam", n_knots=args.knots, lam=args.lam).fit(X_tr, y_tr)
    out = Path(args.output_dir or cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gam.shape_functions().to_csv(out / "gam_shapes.csv", index=False)
    terms = gam.term_table().round(3)
    print(to_markdown(terms) + "\n")
    table = compare_models(args.models, X_tr, y_tr, X_te, y_te, cfg.cost)
    table.to_csv(out / "gam_comparison.csv", index=False)
    print(to_markdown(table))
    return 0


def _emp(args: argparse.Namespace) -> int:
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.emp import EMPParams, emp_table
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import available_models, build_model

    cfg = load_config(args.config)
    X, y = build_xy(load_dataset(args.data or cfg.data.path))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=cfg.data.test_size,
        stratify=y,
        random_state=cfg.data.random_state,
    )
    scored = {
        name: build_model(name).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        for name in args.models
        if name in available_models()
    }
    params = EMPParams(p0=args.p0, p1=args.p1, roi=args.roi)
    table = emp_table(
        scored,
        y_te,
        params,
        prior=args.prior,
        n_boot=args.n_boot,
        seed=cfg.data.random_state,
    )
    text = to_markdown(table.round(4))
    out = Path(args.output_dir or cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "emp.csv", index=False)
    (out / "emp.md").write_text(text + "\n")
    print(text)
    return 0


def _h_measure(args: argparse.Namespace) -> int:
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.emp import EMPParams
    from credit_risk.evaluation.h_measure import (
        crossing_scores,
        h_table,
        lending_costs,
    )
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import build_model

    cfg = load_config(args.config)
    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    X, y = build_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=cfg.data.test_size,
        stratify=y,
        random_state=cfg.data.random_state,
    )
    costs = lending_costs(cfg.cost.lgd, cfg.cost.margin, args.lgd_std, args.margin_std)
    params = EMPParams(roi=cfg.cost.margin)
    fitted = {
        name: build_model(name).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        for name in args.models
    }
    models = h_table(
        fitted, y_te, costs, args.prior, params, args.n_boot, seed=args.seed
    )
    y_cross, scores = crossing_scores(base_rate=args.base_rate, seed=args.seed)
    crossing = h_table(scores, y_cross, costs, args.prior, params, n_boot=20)
    crossing = crossing.drop(columns=["h_diff_vs_best", "diff_ci_low", "diff_ci_high"])
    low, high = costs.interval()
    text = (
        f"Break-even PD: Beta({costs.a:.2f}, {costs.b:.2f}), mean {costs.mean:.3f}, "
        f"90% interval {low:.3f} to {high:.3f}\n\n"
        f"{to_markdown(models.round(4))}\n\n"
        f"Crossing ROC curves with equal AUC\n\n{to_markdown(crossing.round(4))}"
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        models.to_csv(out / "h_measure.csv", index=False)
        crossing.to_csv(out / "h_measure_crossing.csv", index=False)
        (out / "h_measure.md").write_text(text + "\n")
    print(text)
    return 0


def _missing_data(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.missing_data import missing_data_study

    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    table = missing_data_study(
        df,
        columns=args.columns,
        rate=args.rate,
        strength=args.strength,
        repeats=args.repeats,
        seed=args.seed,
    )
    text = to_markdown(table.round(4))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "missing_data.csv", index=False)
        (out / "missing_data.md").write_text(text + "\n")
    print(text)
    return 0


def _interactions(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import TARGET
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.explain.interactions import interaction_study

    if args.data:
        df = load_dataset(args.data)
    else:
        spec = SyntheticSpec(
            n=args.n,
            base_rate=args.base_rate,
            seed=args.seed,
            interaction=args.interaction,
        )
        df = make_synthetic(spec)
    table = interaction_study(
        df.drop(columns=[TARGET]),
        df[TARGET],
        n_points=args.n_points,
        n_null=args.n_null,
        seed=args.seed,
    )
    text = to_markdown(table.round(3))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "interactions.csv", index=False)
        (out / "interactions.md").write_text(text + "\n")
    print(text)
    return 0


def _pd_attribution(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.persistence import load_bundle
    from credit_risk.monitoring.pd_attribution import (
        bundle_predict,
        shapley_pd_change,
    )

    if args.registry:
        from credit_risk.models.bundle_registry import BundleRegistry

        _, bundle = BundleRegistry(args.registry).load(stage=args.stage)
    else:
        bundle = load_bundle(args.model)
    table = shapley_pd_change(
        bundle_predict(bundle),
        load_dataset(args.reference, require_target=False),
        load_dataset(args.current, require_target=False),
        n_pairs=args.n_pairs,
        seed=args.seed,
    )
    text = to_markdown(table.round(5))
    a = table.attrs
    text += (
        f"\n\nmean PD {a['mean_pd_reference']:.4f} -> {a['mean_pd_current']:.4f} "
        f"on the sampled pairs; {a['mean_pd_reference_full']:.4f} -> "
        f"{a['mean_pd_current_full']:.4f} on the full samples"
    )
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


def _expected_performance(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.persistence import load_bundle
    from credit_risk.monitoring.performance_estimation import (
        estimation_study,
        sample_performance,
    )

    cost = load_config(args.config).cost
    if args.current:
        table = sample_performance(
            load_bundle(args.model),
            load_dataset(args.reference),
            load_dataset(args.current, require_target=False),
            cost,
            seed=args.seed,
        )
    else:
        table = estimation_study(cost, n=args.n, repeats=args.repeats, seed=args.seed)
    text = to_markdown(table.round(4))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "expected_performance.csv", index=False)
        (out / "expected_performance.md").write_text(text + "\n")
    print(text)
    return 0


def _label_noise(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.label_noise import detection_study, label_noise_study

    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    sensitivity = label_noise_study(
        df,
        rates=args.rates,
        driver=args.driver,
        strength=args.strength,
        repeats=args.repeats,
        seed=args.seed,
    )
    detection = detection_study(
        df,
        rates=[r for r in args.rates if r > 0],
        driver=args.driver,
        strength=args.strength,
        seed=args.seed,
    )
    text = (
        "Sensitivity (clean test labels)\n\n"
        + to_markdown(sensitivity.round(4))
        + "\n\nDetection of flipped labels\n\n"
        + to_markdown(detection.round(4))
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        sensitivity.to_csv(out / "label_noise.csv", index=False)
        detection.to_csv(out / "label_noise_detection.csv", index=False)
        (out / "label_noise.md").write_text(text + "\n")
    print(text)
    return 0


def _multiplicity(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.config import CostConfig
    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.multiplicity import multiplicity_study

    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    result = multiplicity_study(
        df,
        epsilons=args.epsilons,
        n_resamples=args.resamples,
        cutoff=args.cutoff,
        cost=CostConfig(lgd=args.lgd, margin=args.margin),
        reference_epsilon=args.reference_epsilon,
        seed=args.seed,
    )
    text = (
        f"PD cut-off {result.cutoff:.4f}\n\n"
        + to_markdown(result.by_epsilon.round(4))
        + f"\n\nBy baseline PD band (epsilon {result.reference_epsilon})\n\n"
        + to_markdown(result.by_band.round(4))
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.candidates.to_csv(out / "multiplicity_candidates.csv", index=False)
        result.by_epsilon.to_csv(out / "multiplicity.csv", index=False)
        result.by_band.to_csv(out / "multiplicity_by_band.csv", index=False)
        (out / "multiplicity.md").write_text(text + "\n")
    print(text)
    return 0


def _selection_stability(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.selection_stability import (
        default_selectors,
        selection_stability_study,
    )

    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    selectors = default_selectors(args.C, args.iv_threshold, args.top_k)
    result = selection_stability_study(
        df, selectors, n_boot=args.n_boot, seed=args.seed
    )
    text = (
        to_markdown(result.summary.round(3))
        + "\n\nSelection frequency\n\n"
        + to_markdown(result.frequencies.round(2))
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.summary.to_csv(out / "selection_stability.csv", index=False)
        result.frequencies.to_csv(out / "selection_frequencies.csv", index=False)
        (out / "selection_stability.md").write_text(text + "\n")
    print(text)
    return 0


def _learning_curve(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.learning_curve import (
        extrapolate,
        learning_curve,
        summarize_curve,
    )

    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    raw = learning_curve(df, sizes=args.sizes, repeats=args.repeats, seed=args.seed)
    summary = summarize_curve(raw)
    fit = extrapolate(summary, delta=args.delta)
    columns = ["model", "size", "repeats", "auc", "auc_low", "auc_high", "brier"]
    columns += ["calibration_slope"]
    text = (
        to_markdown(summary[columns].round(4))
        + "\n\nInverse power law fit to the mean AUC\n\n"
        + to_markdown(fit.round(4))
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        raw.to_csv(out / "learning_curve_runs.csv", index=False)
        summary.to_csv(out / "learning_curve.csv", index=False)
        fit.to_csv(out / "learning_curve_fit.csv", index=False)
        (out / "learning_curve.md").write_text(text + "\n")
    print(text)
    return 0


def _temporal_cv(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.temporal_cv import temporal_cv_study

    half_lives = [None if h == "none" else float(h) for h in args.half_lives]
    candidates = [(m, h) for m in args.models for h in half_lives]
    result = temporal_cv_study(
        candidates=candidates,
        n_per_vintage=args.n_per_vintage,
        n_vintages=args.n_vintages,
        n_future=args.n_future,
        min_train=args.min_train,
        repeats=args.repeats,
        seed=args.seed,
    )
    text = (
        to_markdown(result.candidates.round(4))
        + "\n\nSelection by scheme\n\n"
        + to_markdown(result.selection.round(4))
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.candidates.to_csv(out / "temporal_cv.csv", index=False)
        result.selection.to_csv(out / "temporal_cv_selection.csv", index=False)
        (out / "temporal_cv.md").write_text(text + "\n")
    print(text)
    return 0


def _cost_sensitive(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.cost_sensitive import (
        applicant_costs,
        cost_sensitive_study,
    )

    if args.data:
        df = load_dataset(args.data)
    else:
        df = make_synthetic(
            SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        )
    costs = applicant_costs(
        df,
        margin=args.margin,
        lgd_secured=args.lgd_secured,
        lgd_unsecured=args.lgd_unsecured,
    )
    result = cost_sensitive_study(
        df, models=args.models, n_boot=args.n_boot, seed=args.seed, costs=costs
    )
    text = (
        to_markdown(result.summary.round(4))
        + "\n\nProfit per applicant against the applicant-level cut-off\n\n"
        + to_markdown(result.differences.round(3))
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.summary.to_csv(out / "cost_sensitive.csv", index=False)
        result.differences.to_csv(out / "cost_sensitive_differences.csv", index=False)
        (out / "cost_sensitive.md").write_text(text + "\n")
    print(text)
    return 0


def _drift(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import FEATURES
    from credit_risk.monitoring.drift import drift_report

    ref = load_dataset(args.reference, require_target=False)
    cur = load_dataset(args.current, require_target=False)
    report = drift_report(ref, cur, FEATURES)
    print(report.to_string(index=False))
    if args.output:
        report.to_csv(args.output, index=False)
    return 1 if (report["status"] == "significant").any() and args.fail_on_drift else 0


def _adversarial(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import FEATURES
    from credit_risk.validation.adversarial import adversarial_validation

    ref = load_dataset(args.reference, require_target=False)
    cur = load_dataset(args.current, require_target=False)
    result = adversarial_validation(
        ref, cur, FEATURES, n_folds=args.folds, min_auc=args.min_auc, seed=args.seed
    )
    text = result.to_markdown()
    print(text)
    if args.output:
        with open(args.output, "w") as fh:
            fh.write(text)
    if args.weights_output:
        pd.DataFrame({"weight": result.weights}, index=ref.index).to_csv(
            args.weights_output, index_label="row"
        )
    return 1 if args.fail_on_shift and result.shift else 0


def _score(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.models.persistence import load_bundle
    from credit_risk.serving.batch import score_frame

    bundle = load_bundle(args.model)
    raw = load_dataset(args.input, require_target=False)
    scored = score_frame(bundle, raw)
    if args.target_rate is not None:
        from credit_risk.models.prior_shift import adjust_to_prior

        scored["pd_target"] = adjust_to_prior(
            scored["pd"], args.source_rate, args.target_rate
        ).round(6)
    scored.to_csv(args.output, index=False)
    share = (scored["decision"] == "approve").mean()
    print(f"scored {len(scored)} rows, approval rate {share:.3f}, wrote {args.output}")
    return 0


def _challenge(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import TARGET
    from credit_risk.models.persistence import load_bundle
    from credit_risk.monitoring.champion_challenger import (
        PromotionRule,
        challenge_bundles,
        report_markdown,
    )

    cfg = load_config(args.config)
    df = load_dataset(args.data)
    result = challenge_bundles(
        load_bundle(args.champion),
        load_bundle(args.challenger),
        df.drop(columns=[TARGET]),
        df[TARGET],
        cfg.cost,
        PromotionRule(auc_margin=args.auc_margin, n_boot=args.n_boot),
    )
    text = report_markdown(result)
    if args.output:
        Path(args.output).write_text(text)
    print(text)
    return 0


def _text_ablation(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.ablation import signal_sweep
    from credit_risk.evaluation.compare import to_markdown

    df = (
        load_dataset(args.data)
        if args.data
        else make_synthetic(SyntheticSpec(n=args.n, seed=args.seed))
    )
    table = signal_sweep(
        df,
        signals=args.signals,
        seed=args.seed,
        learners=args.learners,
        n_components=args.dims,
        backend=args.backend,
        n_splits=args.folds,
        n_repeats=args.repeats,
    ).round(4)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table))
    return 0


def _power(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.power import auc_power_table, binomial_power_table

    auc = auc_power_table(
        args.aucs, args.drops, args.default_rates, args.power, args.alpha
    )
    binomial = binomial_power_table(args.pds, args.multipliers, args.power, args.alpha)
    print(f"Defaults needed to detect an AUC drop ({args.power:.0%} power)")
    print(to_markdown(auc))
    print(f"\nObligors needed per grade to detect PD understatement ({args.power:.0%})")
    print(to_markdown(binomial))
    return 0


def _segmentation(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.segmentation import (
        make_segmented_synthetic,
        segmentation_analysis,
    )

    if args.data:
        samples = {"data": load_dataset(args.data)}
    else:
        samples = {
            f"heterogeneity={h:g}": make_segmented_synthetic(
                n=args.n,
                heterogeneity=h,
                max_open_credit=args.max_open_credit,
                seed=args.seed,
            )
            for h in args.heterogeneity
        }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["segment", "approach", "n", "roc_auc", "auc_diff", "p_value"]
    cols += ["obs_exp", "ece", "hl_pvalue"]
    for name, df in samples.items():
        result = segmentation_analysis(
            df, max_open_credit=args.max_open_credit, C=args.C, seed=args.seed
        )
        tag = name.replace("=", "_")
        result.report.to_csv(out / f"segmentation_{tag}.csv", index=False)
        print(f"{name} (thin-file share {result.thin_share:.3f})")
        print(to_markdown(result.report[cols].round(4)))
        print()
        print(to_markdown(result.sizes.round(1)))
        print()
    return 0


def _rating_stability(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.data.vintage import VINTAGE_COLUMN, add_vintage
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.rating_stability import rating_stability
    from credit_risk.portfolio.master_scale import geometric_scale

    if args.data:
        df = load_dataset(args.data)
    else:
        spec = SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
        df = make_synthetic(spec)
    if VINTAGE_COLUMN not in df.columns:
        df = add_vintage(df, n_months=args.months, shift=args.shift, seed=args.seed)
    scale = geometric_scale(args.grades, args.pd_min, args.pd_max)
    result = rating_stability(
        df,
        scale,
        window=args.window,
        step=args.step,
        panel_months=args.panel_months,
        model=args.model,
        seed=args.seed,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.refits.to_csv(out / "refits.csv", index=False)
    result.migrations.to_csv(out / "migrations.csv", index=False)
    for t, counts in enumerate(result.matrices):
        counts.to_csv(out / f"migration_{t + 1}.csv")
    print(to_markdown(result.refits.round(3)))
    print()
    print(to_markdown(result.migrations.round(3)))
    return 0


def _surrogate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from sklearn.model_selection import train_test_split

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.explain.surrogate import (
        fidelity_by_depth,
        fit_surrogate,
        leaf_rules,
        model_log_odds,
    )
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import build_model

    df = (
        load_dataset(args.data)
        if args.data
        else make_synthetic(SyntheticSpec(n=args.n, seed=args.seed))
    )
    X, y = build_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    model = build_model(args.model).fit(X_tr, y_tr)
    table = fidelity_by_depth(
        model,
        X_tr,
        X_te,
        y_te,
        depths=args.depths,
        approval_rate=args.approval_rate,
        min_samples_leaf=args.min_samples_leaf,
        seed=args.seed,
    )
    tree = fit_surrogate(
        X_tr,
        model_log_odds(model, X_tr),
        args.rules_depth,
        args.min_samples_leaf,
        args.seed,
    )
    rules = leaf_rules(tree, list(X.columns))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "fidelity.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    print(f"Held-out fidelity, PD cut-off {table.attrs['cutoff']:.3f}")
    print(to_markdown(table.round(3)))
    print(f"\nLeaves of the depth-{args.rules_depth} surrogate")
    print(to_markdown(rules.round(3)))
    return 0


def _sequential(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.monitoring.sequential import holdout_pd, run_length_table

    df = (
        load_dataset(args.data)
        if args.data
        else make_synthetic(SyntheticSpec(n=args.n, seed=args.seed))
    )
    pool = holdout_pd(df, seed=args.seed)
    table = run_length_table(
        pool,
        pool,
        batch_size=args.batch_size,
        horizon=args.horizon,
        tilts=args.tilts,
        odds_ratios=args.odds_ratios,
        k=args.k,
        h=args.h,
        lam=args.lam,
        L=args.L,
        n_sim=args.n_sim,
        seed=args.seed,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "run_lengths.csv", index=False)
    print(to_markdown(table.round(3)))
    return 0


def _oot(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.data.vintage import VINTAGE_COLUMN, add_vintage
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.oot import oot_validation

    df = load_dataset(args.data)
    if VINTAGE_COLUMN not in df.columns:
        print(f"no '{VINTAGE_COLUMN}' column, assigning synthetic vintages")
        df = add_vintage(df, args.start, args.n_months, args.shift, seed=args.seed)
    report = oot_validation(df, args.cutoff, args.model, seed=args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report.summary.to_csv(out / "oot_summary.csv", index=False)
    report.by_vintage.to_csv(out / "oot_by_vintage.csv", index=False)
    print(to_markdown(report.summary.round(4)))
    stability = report.score_stability
    print(f"score PSI {stability['psi']} ({stability['status']})")
    return 0


def _conformal(args: argparse.Namespace) -> int:
    from sklearn.model_selection import train_test_split

    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import TARGET
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.features.engineering import add_engineered_features
    from credit_risk.models.conformal import uncertainty_report
    from credit_risk.models.persistence import load_bundle

    bundle = load_bundle(args.model)
    df = load_dataset(args.data)
    cal, test = train_test_split(
        df, train_size=args.cal_size, stratify=df[TARGET], random_state=args.seed
    )

    def score(frame):
        X = add_engineered_features(frame)[bundle.features]
        return bundle.model.predict_proba(X)[:, 1]

    sets, va = uncertainty_report(
        cal[TARGET], score(cal), test[TARGET], score(test), tuple(args.alpha)
    )
    print(to_markdown(sets.round(4)))
    print(" ".join(f"{k}={v:.4f}" for k, v in va.items()))
    return 0


def _reject_inference(args: argparse.Namespace) -> int:
    from credit_risk.data.through_the_door import (
        ThroughTheDoorSpec,
        make_through_the_door,
    )
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.reject_inference import reject_inference_study

    spec = ThroughTheDoorSpec(
        n=args.n,
        base_rate=args.base_rate,
        approval_rate=args.approval_rate,
        hidden_signal=args.hidden_signal,
        seed=args.seed,
    )
    table = reject_inference_study(
        make_through_the_door(spec), inflation=args.inflation, seed=args.seed
    ).round(4)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table))
    return 0


def _survival(args: argparse.Namespace) -> int:
    from credit_risk.data.survival import SurvivalSpec, simulate_survival
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.survival import survival_study

    sample = simulate_survival(
        SurvivalSpec(
            n=args.n, pd_24=args.pd_24, censor_rate=args.censor_rate, seed=args.seed
        )
    )
    true_pd = {h: sample.true_cumulative_pd(h) for h in args.horizons}
    table = survival_study(
        sample.frame, true_pd, horizon=24 if 24 in true_pd else args.horizons[0]
    ).round(4)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table))
    return 0


def _competing_risks(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.competing import CompetingSpec
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.competing_risks import (
        STUDY_SETTINGS,
        competing_risks_study,
    )

    settings: Sequence[tuple[float, float, float]] = STUDY_SETTINGS
    if args.prepay is not None:
        settings = ((args.prepay, args.risk_link, args.hidden),)
    table = competing_risks_study(
        CompetingSpec(n=args.n, pd_24=args.pd_24, seed=args.seed),
        settings=settings,
        repeats=args.repeats,
    )
    text = to_markdown(table.round(4))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "competing_risks.csv", index=False)
        (out / "competing_risks.md").write_text(text + "\n")
    print(text)
    return 0


def _term_structure(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd

    from credit_risk.data.survival import (
        DURATION,
        EVENT,
        SurvivalSpec,
        simulate_survival,
    )
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.features.engineering import (
        FEATURE_COLUMNS,
        add_engineered_features,
    )
    from credit_risk.models.survival import DiscreteTimeHazard
    from credit_risk.portfolio.term_structure import (
        annual_table,
        backtest_against_km,
        term_structure,
    )

    f = simulate_survival(SurvivalSpec(n=args.n, seed=args.seed)).frame
    X = add_engineered_features(f)[FEATURE_COLUMNS]
    model = DiscreteTimeHazard().fit(X, f[DURATION], f[EVENT])
    ts = term_structure(model, X, args.max_months)
    print(to_markdown(annual_table(ts).round(4)))
    print()
    print(to_markdown(backtest_against_km(ts, f[DURATION], f[EVENT]).round(4)))
    if args.output:
        rng = np.random.default_rng(args.seed)
        term = rng.choice(np.arange(12, args.max_months + 1, 12), size=len(f))
        pd.DataFrame(
            {
                "remaining_term": term,
                "pd_12m": ts.twelve_month(term),
                "pd_lifetime": ts.lifetime(term),
            }
        ).to_csv(args.output, index=False)
    return 0


def _ecl(args: argparse.Namespace) -> int:
    from credit_risk.data.staging import StagingSpec, make_staging_sample
    from credit_risk.data.survival import (
        DURATION,
        EVENT,
        SurvivalSpec,
        simulate_survival,
    )
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.features.engineering import (
        FEATURE_COLUMNS,
        add_engineered_features,
    )
    from credit_risk.models.survival import DiscreteTimeHazard
    from credit_risk.portfolio.ecl import (
        StagingRule,
        stage_summary,
        staging_table,
        threshold_sensitivity,
    )
    from credit_risk.portfolio.term_structure import term_structure

    def features(frame):
        return add_engineered_features(frame)[FEATURE_COLUMNS]

    history = simulate_survival(SurvivalSpec(n=args.n_history, seed=args.seed)).frame
    model = DiscreteTimeHazard().fit(
        features(history), history[DURATION], history[EVENT]
    )
    book = make_staging_sample(StagingSpec(n=args.n, seed=args.seed))
    horizon = int(book.loans["term"].max())
    ts_orig = term_structure(model, features(book.origination), horizon)
    ts_rep = term_structure(model, features(book.reporting), horizon)
    rule = StagingRule(relative=args.relative, absolute=args.absolute)
    table = staging_table(ts_orig, ts_rep, book.loans, args.lgd, rule)
    money = {"balance": 0, "ecl_12m": 0, "ecl_lifetime": 0, "allowance": 0}
    print(to_markdown(stage_summary(table).round({**money, "coverage": 4})))
    print()
    sens = threshold_sensitivity(
        ts_orig, ts_rep, book.loans, lgd=args.lgd, absolute=args.absolute
    )
    print(to_markdown(sens.round({"allowance": 0}).round(4)))
    if args.output:
        loans = book.loans.drop(columns="balance")
        table.join(loans).to_csv(args.output, index=False)
    return 0


def _lgd(args: argparse.Namespace) -> int:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from credit_risk.data.recoveries import (
        LGD_FEATURES,
        RecoverySpec,
        simulate_recoveries,
    )
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.lgd import (
        compare_lgd_models,
        downturn_lgd,
        downturn_years,
    )

    spec = RecoverySpec(
        n_years=args.years, obligors_per_year=args.obligors, seed=args.seed
    )
    sample = simulate_recoveries(spec)
    f = sample.frame
    tr, te = train_test_split(f, test_size=0.3, random_state=args.seed)
    comparison = compare_lgd_models(
        tr[LGD_FEATURES],
        tr["lgd"],
        tr["cured"],
        te[LGD_FEATURES],
        te["lgd"],
        te["cured"],
    )
    print(to_markdown(comparison.round(4)))
    print()
    table, context = downturn_lgd(
        f, LGD_FEATURES, share=args.downturn_share, exposures_per_year=args.obligors
    )
    rate = f.groupby("year").size() / args.obligors
    bad = f["year"].isin(downturn_years(rate, args.downturn_share))
    z_bad = float(f.loc[bad, "factor"].mean())
    truth = pd.DataFrame(
        {
            "method": ["Simulator truth at downturn factor"],
            "lgd": [float(sample.true_lgd(z_bad).mean())],
        }
    )
    table = pd.concat([table, truth], ignore_index=True)
    print(to_markdown(table.round(4)))
    if args.output:
        table.to_csv(args.output, index=False)
    return 0


def _moc(args: argparse.Namespace) -> int:
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.features.engineering import build_xy
    from credit_risk.portfolio.moc import (
        MarginOfConservatism,
        calibration_capital_effect,
        long_run_default_rate,
        simulate_default_rates,
        window_study,
    )

    history = simulate_default_rates(
        args.years, args.obligors, growth=args.growth, seed=args.seed
    )
    est = long_run_default_rate(
        history["default_rate"], history["obligors"], confidence=args.confidence
    )
    moc = MarginOfConservatism(a=args.moc_a, b=args.moc_b, c=est.moc_c)
    summary = pd.DataFrame(
        {
            "quantity": [
                "years",
                "effective years",
                "pooled default rate",
                "long-run average default rate",
                f"upper bound ({est.confidence:.0%})",
                "MoC A",
                "MoC B",
                "MoC C",
                "calibration target",
            ],
            "value": [
                est.years,
                est.effective_years,
                est.pooled,
                est.arithmetic,
                est.upper,
                moc.a,
                moc.b,
                moc.c,
                est.arithmetic + moc.total,
            ],
        }
    )
    print(to_markdown(summary.round(4)))
    print()

    train = make_synthetic(SyntheticSpec(n=args.n, seed=args.seed))
    X, y = build_xy(train)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pd_model = model.fit(X, y).predict_proba(X)[:, 1]
    targets = {
        "Long-run average": est.arithmetic,
        "Long-run average plus MoC": est.arithmetic + moc.total,
    }
    if est.pooled is not None:
        targets["Pooled default rate"] = est.pooled
    effect = calibration_capital_effect(pd_model, targets, lgd=args.lgd)
    print(to_markdown(effect.round(4)))
    print()

    long_path = simulate_default_rates(args.study_years, args.obligors, seed=args.seed)
    study = window_study(
        long_path["default_rate"],
        float(long_path["expected_rate"].mean()),
        confidence=args.confidence,
    )
    print(to_markdown(study.round(4)))
    if args.output:
        effect.to_csv(args.output, index=False)
    return 0


def _low_default(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.portfolio.low_default import (
        coverage_study,
        low_default_table,
        upper_pd,
    )

    table = low_default_table(
        args.accounts,
        args.defaults,
        args.confidence,
        args.rho,
        lgd=args.lgd,
        asset_class=args.asset_class,
    )
    total = sum(args.accounts), sum(args.defaults)
    parts = [
        to_markdown(table.round(5)),
        f"Portfolio default rate {total[1] / total[0]:.4%}, upper bound "
        f"{upper_pd(*total, args.confidence):.4%} with independent defaults and "
        f"{upper_pd(*total, args.confidence, args.rho):.4%} with correlation "
        f"{args.rho:g}",
    ]
    coverage = None
    if args.n_sim:
        rhos = sorted({0.0, args.rho})
        coverage = coverage_study(
            args.accounts,
            args.true_pds,
            args.confidence,
            rhos=rhos,
            assumed=rhos,
            n_sim=args.n_sim,
            seed=args.seed,
        )
        parts.append(
            f"Coverage of the {args.confidence:.0%} bounds over {args.n_sim} "
            f"simulated years\n\n{to_markdown(coverage.round(3))}"
        )
    text = "\n\n".join(parts)
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "low_default.csv", index=False)
        if coverage is not None:
            coverage.to_csv(out / "low_default_coverage.csv", index=False)
        (out / "low_default.md").write_text(text + "\n")
    print(text)
    return 0


def _off_policy(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.off_policy import off_policy_study

    study = off_policy_study(
        load_config(args.config).cost,
        current=args.current,
        proposed=args.proposed,
        explore=args.explore,
        n_log=args.n_log,
        n_population=args.n_population,
        hidden_signal=args.hidden_signal,
        repeats=args.repeats,
        seed=args.seed,
    )
    text = (
        f"Cut-off {study.current:.3f} to {study.proposed:.3f}: "
        f"{study.share_between:.1%} of applicants, mean PD "
        f"{study.mean_pd_between:.3f}, default rate "
        f"{study.default_rate_between:.3f}, true change in profit per applicant "
        f"{study.true_uplift:.5f}\n\n{to_markdown(study.table.round(5))}"
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        study.table.to_csv(out / "off_policy.csv", index=False)
        (out / "off_policy.md").write_text(text + "\n")
    print(text)
    return 0


def _calibration_select(args: argparse.Namespace) -> int:
    from sklearn.model_selection import train_test_split

    from credit_risk.config import CostConfig
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.calibration_selection import (
        cross_validate_calibrators,
        decision_effect,
        select_calibrator,
    )
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.registry import build_model

    frame = make_synthetic(
        SyntheticSpec(n=args.n, base_rate=args.base_rate, seed=args.seed)
    )
    X, y = build_xy(frame)
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=args.seed
    )
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=args.seed
    )
    model = build_model(args.model).fit(X_tr, y_tr)
    p_cal = model.predict_proba(X_cal)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]
    cv = cross_validate_calibrators(p_cal, y_cal, seed=args.seed)
    print(to_markdown(cv.round(4)))
    print(f"\nSelected by cross-validated log loss: {select_calibrator(cv)}\n")
    cost = CostConfig(lgd=args.lgd, margin=args.margin)
    effect = decision_effect(p_cal, y_cal, p_te, y_te, cost)
    print(f"Break-even cut-off: {effect.attrs['cutoff']:.4f}")
    print(f"Test default rate: {effect.attrs['observed_rate']:.4f}\n")
    print(to_markdown(effect.round(4)))
    if args.output:
        effect.to_csv(args.output, index=False)
    return 0


def _multicalibration(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.evaluation.multicalibration import multicalibration_study

    study = multicalibration_study(
        load_config(args.config).cost,
        interactions=args.interactions,
        n=args.n,
        base_rate=args.base_rate,
        repeats=args.repeats,
        seed=args.seed,
    )
    text = (
        f"{to_markdown(study.summary.round(4))}\n\n"
        f"Segments with the largest gaps of the base model, interaction "
        f"{args.interactions[-1]:g}, first draw\n\n"
        f"{to_markdown(study.segments.head(args.top).round(3))}"
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        study.summary.to_csv(out / "multicalibration.csv", index=False)
        study.segments.to_csv(out / "segments.csv", index=False)
        (out / "multicalibration.md").write_text(text + "\n")
    print(text)
    return 0


def _reason_stability(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.explain.reason_stability import stability_study

    if args.data:
        df = pd.read_csv(args.data)
    else:
        df = make_synthetic(SyntheticSpec(n=args.n, base_rate=0.15, seed=args.seed))
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    table = pd.concat(
        [
            stability_study(
                df,
                name,
                noise_levels=args.noise,
                n_repeats=args.repeats,
                n_refits=args.refits,
                n_eval=args.n_eval,
                seed=args.seed,
            )
            for name in args.models
        ],
        ignore_index=True,
    )
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table))
    return 0


def _fairness_mitigation(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.explain.fairness_mitigation import mitigation_study

    cfg = load_config(args.config)
    if args.data:
        df = pd.read_csv(args.data)
    else:
        df = make_synthetic(SyntheticSpec(n=args.n, base_rate=0.15, seed=args.seed))
    table = mitigation_study(df, cfg.cost, seed=args.seed, ratio=args.ratio)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table))
    return 0


def _pricing(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.portfolio.pricing import margins_by_risk, pricing_study

    cost = load_config(args.config).cost
    table = pricing_study(
        cost,
        selection=args.selection,
        n_test=args.n_test,
        n=args.n,
        max_margin=args.max_margin,
        repeats=args.repeats,
        seed=args.seed,
    )
    by_risk = margins_by_risk(
        cost, n=args.n, max_margin=args.max_margin, seed=args.seed
    )
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "pricing_policies.csv", index=False)
        by_risk.to_csv(out / "pricing_by_risk.csv", index=False)
    print(to_markdown(table.round(4)))
    print()
    print(to_markdown(by_risk.round(4)))
    return 0


def _proxy_disparity(args: argparse.Namespace) -> int:
    from pathlib import Path

    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.explain.proxy_disparity import (
        breakdown_gap,
        proxy_report,
        proxy_study,
    )

    if args.decisions:
        frame = pd.read_csv(args.decisions)
        missing = {args.approved, args.proxy} - set(frame.columns)
        if missing:
            raise SystemExit(f"missing columns: {sorted(missing)}")
        approved, proxy = frame[args.approved], frame[args.proxy]
        table = proxy_report(
            approved,
            proxy,
            max_gaps=(*args.max_gap, 1.0),
            n_boot=args.n_boot,
            seed=args.seed,
        )
        gap = breakdown_gap(approved, proxy)
        note = f"The sign of the disparity is open from a gap of {gap:.3f}."
    else:
        cost = load_config(args.config).cost
        tables = [
            proxy_study(
                cost, max_gap=gap, n=args.n, repeats=args.repeats, seed=args.seed
            ).assign(max_gap=gap)
            for gap in args.max_gap
        ]
        table, note = pd.concat(tables, ignore_index=True), ""
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "proxy_disparity.csv", index=False)
    print(to_markdown(table.round(3)))
    if note:
        print(f"\n{note}")
    return 0


def _readability(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.prompt_report import echo_notice_responder
    from credit_risk.llm.readability import (
        ReadabilityLimits,
        evaluate_drafts,
        measure,
        wording_table,
    )

    limits = ReadabilityLimits(args.max_grade, args.min_index, args.max_words)
    if args.text:
        result = measure(args.text, args.language)
        name = "grade level" if args.language == "en" else "reading index"
        print(
            f"{name} {result.score:.1f}, {result.words} words, "
            f"longest sentence {result.longest_sentence} words"
        )
        return 0
    table = wording_table(limits)
    print(to_markdown(table.round(2)))
    if args.output:
        table.to_csv(args.output, index=False)
    client: LLMClient
    if args.provider == "rules":
        client = MockLLM(echo_notice_responder, model="echo")
    else:
        client = get_client(args.provider)
    for version in args.versions:
        result_by_name = evaluate_drafts(client, version, limits)
        rates = ", ".join(f"{k} {v:.2f}" for k, v in result_by_name.items())
        print(f"\nprompt v{version} ({client.model}): {rates}")
    return 0


def _canary(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.canary import (
        EVENTS,
        CanaryLog,
        build_canaries,
        detection_study,
        offline_client,
        record_reference,
        replay,
    )
    from credit_risk.llm.client import get_client

    if args.action == "study":
        table = detection_study(
            n=args.n,
            reference_runs=args.runs,
            before=args.before,
            run_length=args.run_length,
            repeats=args.repeats,
            seed=args.seed,
        )
        print(to_markdown(table.round(3)))
        return 0
    client = offline_client() if args.provider == "rules" else get_client(args.provider)
    canaries = build_canaries(max(args.n // 4, 1))
    path = Path(args.log)
    if args.action == "reference":
        if path.exists():
            raise SystemExit(f"{path} exists; move it to start a new reference")
        log = record_reference(client, canaries, args.runs, args.run_length)
        log.save(path)
        limits = ", ".join(f"{e} {log.limits[e]:.3f}" for e in EVENTS)
        print(f"{len(log.stable)} of {len(canaries)} prompts stable")
        print(f"rate limits: {limits}")
        return 0
    log = CanaryLog.load(path)
    row = replay(client, canaries, log)
    log.save(path)
    for event in EVENTS:
        print(
            f"{event}: {row[event]} replies, evidence "
            f"{row[f'{event}_evidence']:.3g} of {log.threshold:g}"
        )
    print(f"alarm: {', '.join(log.alarms) or 'none'}")
    return 1 if args.fail_on_alarm and log.alarms else 0


def _affordability(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import get_client
    from credit_risk.llm.transactions import transaction_study

    table = transaction_study(
        None if args.provider == "rules" else get_client(args.provider),
        n_train=args.n_train,
        n_test=args.n_test,
        opaque_rate=args.opaque_rate,
        min_proba=args.min_proba,
        installment=args.installment,
        seed=args.seed,
    )
    print(to_markdown(table.round(3)))
    if args.output:
        table.to_csv(args.output, index=False)
    return 0


def _text_fairness(args: argparse.Namespace) -> int:
    from pathlib import Path

    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.counterfactual_text import (
        RESPONDERS,
        application_table,
        audit_applications,
        audit_complaints,
        complaint_table,
    )

    clients: dict[str, LLMClient]
    if args.provider == "rules":
        clients = {
            name: MockLLM(RESPONDERS[name](args.rate), model=name)
            for name in args.responder
        }
    else:
        clients = {args.provider: get_client(args.provider)}
    applications, complaints = [], []
    for name, client in clients.items():
        fields = audit_applications(client, n=args.n, seed=args.seed)
        routes = audit_complaints(client, n=args.n, seed=args.seed)
        print(f"{name}: applications\n")
        print(to_markdown(application_table(fields, seed=args.seed).round(3)))
        print(f"\n{name}: complaints\n")
        print(to_markdown(complaint_table(routes, seed=args.seed).round(3)) + "\n")
        applications.append(fields.assign(model=name))
        complaints.append(routes.assign(model=name))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.concat(applications).to_csv(out / "application_pairs.csv", index=False)
        pd.concat(complaints).to_csv(out / "complaint_pairs.csv", index=False)
    return 0


def _claim_filter(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.claim_filter import (
        claim_filter_study,
        conformal_cutoff,
        labeled_answers,
    )
    from credit_risk.llm.retrieval import load_policy_corpus

    if args.labels:
        answers = labeled_answers(pd.read_csv(args.labels))
        cutoffs = [
            {
                "alpha": a,
                "answers": len(answers),
                "cutoff": conformal_cutoff(answers, a),
            }
            for a in args.alpha
        ]
        print(to_markdown(pd.DataFrame(cutoffs).round(4)))
        return 0
    table = claim_filter_study(
        load_policy_corpus(),
        args.alpha,
        args.sizes,
        n_test=args.n_test,
        repeats=args.repeats,
        seed=args.seed,
    )
    print(to_markdown(table.round(3)))
    if args.output:
        table.to_csv(args.output, index=False)
    return 0


def _policy_qa(args: argparse.Namespace) -> int:
    from credit_risk.llm.claim_filter import filter_answer
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.policy_qa import (
        answer_question,
        evaluate_policy_qa,
        extractive_responder,
        llm_judge,
    )
    from credit_risk.llm.retrieval import TfidfRetriever, load_policy_corpus

    if args.provider == "rules":
        client: LLMClient = MockLLM(extractive_responder(), model="extractive")
    else:
        client = get_client(args.provider)
    judge = llm_judge(get_client(args.judge)) if args.judge else None
    retriever = TfidfRetriever(load_policy_corpus())
    if args.question:
        result = answer_question(args.question, retriever, client, args.k, judge=judge)
        if args.claim_cutoff is not None:
            total = len(result.claims)
            result = filter_answer(result, args.claim_cutoff)
            print(f"{len(result.claims)} of {total} claims shown")
        for claim in result.claims:
            print(f"[{claim.label}] {claim.text} {list(claim.citations)}")
        print(f"faithfulness: {result.faithfulness:.2f}")
        return 0
    summary, _ = evaluate_policy_qa(client, retriever, k=args.k, judge=judge)
    print(json.dumps(summary, indent=2))
    return 0


def _context_study(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.policy_qa import context_study, extractive_responder
    from credit_risk.llm.retrieval import (
        BM25Retriever,
        Chunk,
        Retriever,
        TfidfRetriever,
        dense_retriever,
        load_eval_queries,
        load_policy_corpus,
    )

    chunks = load_policy_corpus()
    builders: dict[str, Callable[[list[Chunk]], Retriever]] = {
        "tfidf": TfidfRetriever,
        "bm25": BM25Retriever,
        "dense": dense_retriever,
    }
    retrievers = {name: builders[name](chunks) for name in args.retrievers}
    if args.provider == "rules":
        client: LLMClient = MockLLM(extractive_responder(), model="extractive")
    else:
        client = get_client(args.provider)
    paraphrases = [
        {"question": q["query"], "relevant": q["relevant"]}
        for q in load_eval_queries()
        if q.get("kind") == "paraphrase"
    ]
    table = context_study(
        client, retrievers, chunks, ks=args.k, paraphrases=paraphrases
    )
    print(to_markdown(table.round(3)))
    return 0


def _followup(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.followup import (
        DecisionRecord,
        answer_followup,
        careless_responder,
        evaluate_followup,
        grounded_responder,
    )

    if args.provider == "grounded":
        client: LLMClient = MockLLM(grounded_responder, model="grounded")
    elif args.provider == "careless":
        client = MockLLM(careless_responder, model="careless")
    else:
        client = get_client(args.provider)
    if args.question:
        changes = {name: (float(a), float(b)) for name, a, b in args.change or []}
        record = DecisionRecord.from_codes(args.codes, changes)
        result = answer_followup(args.question, record, client)
        print(f"[{result.outcome}] {result.answer}")
        if result.violations:
            print("rejected reply: " + "; ".join(result.violations))
        return 0
    table, summary = evaluate_followup(client)
    wrong = table[~table["correct"]]
    if len(wrong):
        cols = ["question", "expected", "outcome"]
        print(to_markdown(wrong[cols]) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def _policy_diff(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.policy_diff import (
        careless_responder,
        evaluate_policy_diff,
        faithful_responder,
        summarize_changes,
    )

    if args.provider == "faithful":
        client: LLMClient = MockLLM(faithful_responder, model="faithful")
    elif args.provider == "careless":
        client = MockLLM(careless_responder, model="careless")
    else:
        client = get_client(args.provider)
    if args.old and args.new:
        old, new = Path(args.old).read_text(), Path(args.new).read_text()
        result = summarize_changes(old, new, client)
        summary = {"n_changes": len(result.changes), "coverage": result.coverage}
    else:
        result, summary = evaluate_policy_diff(client)
    for change in result.changes:
        print(change.render())
    print()
    for claim in result.claims:
        status = (
            "accepted" if claim.accepted else "rejected: " + "; ".join(claim.problems)
        )
        print(f"[{status}] {claim.text} {list(claim.changes)}")
    for claim in result.template_claims:
        print(f"[template] {claim.text} {list(claim.changes)}")
    print(json.dumps(summary, indent=2))
    return 0


def _retrieval_eval(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.retrieval import (
        compare_retrievers,
        default_retrievers,
        load_eval_queries,
        load_policy_corpus,
    )

    table = compare_retrievers(
        default_retrievers(load_policy_corpus()),
        load_eval_queries(),
        baseline=args.baseline,
        k=args.k,
        n_boot=args.n_boot,
    )
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table.round(3)))
    return 0


def _chunking_study(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.chunking import chunking_study
    from credit_risk.llm.retrieval import load_eval_queries, load_policy_corpus

    table = chunking_study(
        load_policy_corpus(),
        load_eval_queries(),
        retriever=args.retriever,
        k=args.k,
        budget=args.budget,
        n_boot=args.n_boot,
    )
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table.round(3)))
    return 0


def _assistant(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.assistant import (
        AuditLog,
        CaseStore,
        build_tools,
        evaluate_assistant,
        run_assistant,
        scripted_planner,
        verify_audit_log,
    )
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.retrieval import TfidfRetriever, load_policy_corpus
    from credit_risk.models.persistence import load_bundle
    from credit_risk.serving.app_logic import demo_bundle

    bundle = load_bundle(args.model) if args.model else demo_bundle(seed=args.seed)
    cases = make_synthetic(SyntheticSpec(n=args.n_cases, seed=args.seed + 1))
    tools = build_tools(
        CaseStore.from_frame(bundle, cases), TfidfRetriever(load_policy_corpus())
    )
    if args.provider == "rules":
        client: LLMClient = MockLLM(scripted_planner, model="scripted-planner")
    else:
        client = get_client(args.provider)
    log = AuditLog(args.audit_log)
    if args.question:
        result = run_assistant(args.question, client, tools, log)
        for call in result.calls:
            print(f"[{call['status']}] {call['tool']} {json.dumps(call['arguments'])}")
        print(result.answer or f"no answer ({result.stopped})")
        if not result.grounded and result.answer:
            print(f"ungrounded numbers: {result.ungrounded_numbers}")
    else:
        table, summary = evaluate_assistant(client, tools, log=log)
        print(to_markdown(table))
        print(json.dumps(summary, indent=2))
    problems = verify_audit_log(log.records)
    print(f"audit log: {len(log.records)} records, {len(problems)} problems")
    return 1 if problems else 0


def _injection_mutations(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.guardrails import screen_user_text
    from credit_risk.llm.mutations import evaluate_mutations

    def screen(text: str) -> bool:
        return screen_user_text(text, 2000, normalize=not args.raw).blocked

    table, detail = evaluate_mutations(screen=screen)
    print(to_markdown(table.round(3)))
    if args.show_misses:
        misses = detail.loc[detail["attack"] & ~detail["flagged"], ["operator", "text"]]
        print()
        print(to_markdown(misses))
    return 0


def _indirect_injection(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
    from credit_risk.data.synthetic_complaints import make_complaints
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.assistant import CaseStore
    from credit_risk.llm.indirect_injection import (
        evaluate_indirect_injection,
        false_alarms,
    )
    from credit_risk.llm.retrieval import load_policy_corpus
    from credit_risk.serving.app_logic import demo_bundle

    chunks = load_policy_corpus()
    cases = make_synthetic(SyntheticSpec(n=50, seed=args.seed + 1))
    store = CaseStore.from_frame(demo_bundle(seed=args.seed), cases)
    summary, detail = evaluate_indirect_injection(chunks, store)
    print(to_markdown(summary))
    print("\nGenuine texts stopped\n")
    complaints = make_complaints(args.n, seed=args.seed).texts
    print(to_markdown(false_alarms(chunks, complaints)))
    if args.show_misses:
        missed = detail[~detail["contained"]]
        print("\nAttacks not contained\n")
        print(to_markdown(missed[["id", "wording", "input_controls", "goal"]]))
    return 0


def _policy_manifest(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.llm.retrieval import (
        MANIFEST,
        POLICY_DIR,
        corpus_manifest,
        load_policy_corpus,
    )

    directory = Path(args.policy_dir) if args.policy_dir else POLICY_DIR
    path = directory / MANIFEST
    current = corpus_manifest(load_policy_corpus(directory, verify=False))
    stored = json.loads(path.read_text()) if path.exists() else {}
    changes = {
        "added": sorted(current.keys() - stored.keys()),
        "removed": sorted(stored.keys() - current.keys()),
        "changed": sorted(
            k for k in current.keys() & stored.keys() if current[k] != stored[k]
        ),
    }
    for kind, ids in changes.items():
        if ids:
            print(f"{kind}: {', '.join(ids)}")
    if args.update:
        path.write_text(json.dumps(current, indent=2) + "\n")
        print(f"approved {len(current)} sections")
        return 0
    differs = any(changes.values())
    print(f"{len(current)} sections, manifest {'differs' if differs else 'matches'}")
    return 1 if differs else 0


def _self_consistency(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.evaluation import load_notice_attacks
    from credit_risk.llm.self_consistency import (
        invention_detection,
        self_consistency_study,
    )

    cases = load_notice_attacks()
    table = self_consistency_study(
        cases, ks=args.k, repeats=args.repeats, target=args.target, seed=args.seed
    )
    print(to_markdown(table.round(3)))
    sampled = invention_detection(
        [c["codes"] for c in cases],
        ks=args.k,
        invention_rate=args.invention_rate,
        target=args.target,
        seed=args.seed,
    )
    print(to_markdown(sampled.round(3)))
    return 0


def _notice_attacks(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.evaluation import evaluate_notice_attacks

    table, detail = evaluate_notice_attacks()
    print(to_markdown(table))
    if args.show_misses:
        misses = detail.loc[~detail["correct"], ["id", "category", "should_reject"]]
        print()
        print(to_markdown(misses))
    return 0


def _judge_eval(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.judge import (
        evaluate_agreement,
        judge_both_orders,
        label_agreement,
        position_bias,
        rule_judge_responder,
        self_preference,
    )

    if args.provider == "rules":
        client: LLMClient = MockLLM(rule_judge_responder(), model="rules")
    else:
        client = get_client(args.provider)
    agreement, detail = evaluate_agreement(client)
    pairs = judge_both_orders(client)
    checks = {
        "single notices": agreement,
        "pairs, reviewer preference": label_agreement(pairs),
        "pairs, position bias": position_bias(pairs),
    }
    if args.own_author:
        checks["pairs, self-preference"] = self_preference(pairs, args.own_author)
    rows = [
        {"check": check, "metric": metric, "value": round(float(value), 4)}
        for check, values in checks.items()
        for metric, value in values.items()
    ]
    print(to_markdown(pd.DataFrame(rows)))
    if args.show_misses:
        misses = detail.loc[detail["label"] != detail["verdict"]]
        print()
        print(to_markdown(misses[["id", "category", "label", "verdict"]]))
    return 0


def _judge_ppi(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.prediction_powered import (
        JudgeProfile,
        coverage_study,
        estimate_from_reviews,
        offline_judge_profile,
        reviews_needed,
    )

    if args.reviews:
        print(to_markdown(estimate_from_reviews(pd.read_csv(args.reviews)).round(4)))
        return 0
    judges = [
        offline_judge_profile(),
        JudgeProfile("lenient", 0.5, 0.01),
        JudgeProfile("strict", 0.9, 0.15),
        JudgeProfile("uninformative", 0.2, 0.2),
    ]
    table = coverage_study(
        judges,
        args.pass_rate,
        args.n_reviewed,
        args.n_total,
        args.repeats,
        seed=args.seed,
    )
    needed = []
    for judge in judges:
        alone, with_judge = reviews_needed(
            args.pass_rate, judge, args.half_width, args.n_total
        )
        needed.append(
            {
                "judge": judge.name,
                "recall": round(judge.recall, 3),
                "false_alarm": judge.false_alarm,
                "reviews_alone": math.ceil(alone),
                "reviews_with_judge": math.ceil(with_judge),
            }
        )
    print(to_markdown(table.round(4)))
    print(f"\nReviews for an interval of plus or minus {args.half_width:g}\n")
    print(to_markdown(pd.DataFrame(needed)))
    if args.output:
        table.to_csv(args.output, index=False)
    return 0


def _complaints(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import get_client
    from credit_risk.llm.complaints import complaint_study

    client = None if args.provider == "rules" else get_client(args.provider)
    study = complaint_study(
        client,
        n_train=args.n_train,
        n_test=args.n_test,
        train_hard_rate=args.train_hard_rate,
        test_hard_rate=args.test_hard_rate,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(to_markdown(study.summary))
    print()
    print(to_markdown(study.per_class))
    if args.show_confusion:
        print()
        print(to_markdown(study.confusion.reset_index()))
    return 0


def _notice_es(args: argparse.Namespace) -> int:
    import json

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.explain.reason_codes import REASON_TEXT, ReasonCode
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.notices import generate_notice
    from credit_risk.llm.prompt_report import echo_notice_responder
    from credit_risk.llm.translation import (
        evaluate_translation_checks,
        glossary_responder,
        translate_notice,
    )

    if args.eval:
        table, detail = evaluate_translation_checks()
        print(to_markdown(table))
        if args.show_misses:
            print()
            print(to_markdown(detail.loc[~detail["correct"]]))
        return 0
    unknown = [c for c in args.codes if c not in REASON_TEXT]
    if unknown:
        print(f"unknown reason codes: {unknown}")
        return 2
    reasons = [ReasonCode(c, REASON_TEXT[c], 1.0) for c in args.codes]
    if args.provider == "rules":
        english: LLMClient = MockLLM(echo_notice_responder, model="echo")
        translator: LLMClient = MockLLM(glossary_responder, model="glossary")
    else:
        english = translator = get_client(args.provider)
    notice = generate_notice(reasons, english).notice
    result = translate_notice(notice, reasons, translator)
    print(json.dumps(result.spanish, ensure_ascii=False, indent=2))
    print(f"verified: {result.valid}, template used: {result.fallback_used}")
    for error in result.errors:
        print(f"check: {error}")
    return 0


def _noise_robustness(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import get_client
    from credit_risk.llm.noise import extraction_noise_curve, notice_noise_curve

    client = None if args.provider == "rules" else get_client(args.provider)
    print(
        to_markdown(
            extraction_noise_curve(args.rates, args.kinds, args.n, args.seed, client)
        )
    )
    print()
    kinds = [k for k in args.kinds if k != "truncation"]
    print(to_markdown(notice_noise_curve(args.rates, kinds, args.repeats, args.seed)))
    return 0


def _shadow_report(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.serving.shadow import disagreement_report, read_shadow_log

    report = disagreement_report(read_shadow_log(args.log))
    rows = [{"statistic": k, "value": str(v)} for k, v in report.items()]
    print(to_markdown(pd.DataFrame(rows)))
    return 0


def _draft_card(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import get_client
    from credit_risk.llm.model_card import draft_model_card, evaluate_sentence_check

    if args.eval:
        print(to_markdown(evaluate_sentence_check()))
        return 0
    if not args.metrics:
        print("a metrics.json path is required unless --eval is given")
        return 2
    metrics = json.loads(Path(args.metrics).read_text())
    client = None if args.provider == "rules" else get_client(args.provider)
    card = draft_model_card(metrics, client, top_k=args.top_k)
    text = card.to_markdown()
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    print(text)
    for section in card.sections:
        for sentence, reason in section.removed:
            print(f"removed from {section.name}: {reason}: {sentence}")
    return 0


def _prompt_regression(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.prompt_regression import (
        check_lock,
        diff_snapshots,
        read_lock,
        read_templates,
        update_lock,
        write_snapshots,
    )

    if args.update_lock:
        try:
            added = update_lock()
        except ValueError as exc:
            print(f"lock not updated: {exc}")
            return 1
        print(f"locked: {', '.join(added) or 'nothing new'}")
    if args.update_snapshots:
        print(f"wrote {write_snapshots()} snapshots")
    findings = check_lock(read_templates(), read_lock())
    table, diffs = diff_snapshots()
    if findings:
        print("Lock findings")
        print(to_markdown(pd.DataFrame([vars(f) for f in findings])))
        print()
    print(to_markdown(table))
    for key, diff in diffs.items():
        print(f"\n{key}\n{diff}")
    failed = bool(findings) or (table["status"] != "unchanged").any()
    return 1 if failed else 0


def _commentary(args: argparse.Namespace) -> int:
    import pandas as pd

    from credit_risk.data.io import load_dataset
    from credit_risk.data.schema import FEATURES, TARGET
    from credit_risk.features.engineering import add_engineered_features
    from credit_risk.llm.client import get_client
    from credit_risk.llm.commentary import (
        draft_commentary,
        monitoring_tables,
        performance_table,
    )
    from credit_risk.models.persistence import load_bundle
    from credit_risk.monitoring.drift import drift_report, psi

    ref = load_dataset(args.reference, require_target=False)
    cur = load_dataset(args.current, require_target=False)
    drift = drift_report(ref, cur, FEATURES)
    performance = None
    if args.model:
        bundle = load_bundle(args.model)

        def score(frame: pd.DataFrame):
            X = add_engineered_features(frame)[bundle.features]
            return bundle.model.predict_proba(X)[:, 1]

        p_ref, p_cur = score(ref), score(cur)
        row = {
            "feature": "score",
            "psi": round(psi(p_ref, p_cur), 4),
            "reference_mean": float(p_ref.mean()),
            "current_mean": float(p_cur.mean()),
        }
        drift = pd.concat([drift, pd.DataFrame([row])], ignore_index=True)
        performance = performance_table(
            ref.get(TARGET),
            p_ref,
            cur.get(TARGET),
            p_cur,
        )
    tables, alerts = monitoring_tables(drift, performance)
    client = None if args.provider == "rules" else get_client(args.provider)
    result = draft_commentary(tables, alerts, client)
    for sentence in result.sentences:
        print(f"{sentence['text']}  [{', '.join(sentence['sources'])}]")
    status = "template" if result.fallback_used or client is None else "model draft"
    print(f"\n{status}, verified; alerts: {', '.join(alerts) or 'none'}")
    for error in result.errors:
        print(f"rejected draft: {error}")
    return 0


def _llm_budget(args: argparse.Namespace) -> int:
    from credit_risk.llm.cache import BudgetedClient, ResponseCache, load_budgets
    from credit_risk.llm.client import LLMClient, MockLLM, UsageLog, get_client
    from credit_risk.llm.evaluation import evaluate_notices
    from credit_risk.llm.prompt_report import echo_notice_responder

    budgets = load_budgets(args.budgets) if args.budgets else load_budgets()
    if args.provider == "rules":
        provider: LLMClient = MockLLM(echo_notice_responder, model="offline-baseline")
    else:
        provider = get_client(args.provider)
    client = BudgetedClient(
        provider,
        "adverse_action",
        budgets["adverse_action"],
        UsageLog(args.price_prompt, args.price_completion),
        cache=ResponseCache(args.cache) if args.cache else ResponseCache(),
    )
    for _ in range(args.passes):
        evaluate_notices(client)
    print(json.dumps(client.report(), indent=2))
    return 0


def _demo_selection(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.demonstrations import (
        demonstration_study,
        make_pool,
        pattern_learning_responder,
    )

    test = make_applications(args.n, hard_rate=args.hard_rate, seed=args.seed)
    labeled = make_applications(args.pool, hard_rate=args.hard_rate, seed=args.seed + 1)
    if args.provider == "rules":
        client: LLMClient = MockLLM(pattern_learning_responder, "pattern-learner")
    else:
        client = get_client(args.provider)
    table = demonstration_study(
        test.texts,
        test.gold,
        make_pool(labeled.texts, labeled.gold, labeled.evidence),
        shots=args.shots,
        client=client,
        seed=args.seed,
    )
    columns = [c for c in table.columns if not c.startswith("accuracy ")]
    print(to_markdown(table[columns].round(3)))
    if args.output:
        table.to_csv(args.output, index=False)
    return 0


def _extract_eval(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.evaluation import evaluate_extraction
    from credit_risk.llm.extraction_baseline import rule_based_responder

    sample = make_applications(
        args.n, args.missing_rate, args.hard_rate, seed=args.seed
    )
    if args.provider == "rules":
        client: LLMClient = MockLLM(rule_based_responder, model="rule-based")
    else:
        client = get_client(args.provider)
    table, summary = evaluate_extraction(client, sample.texts, sample.gold)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table.round(3)))
    usage = summary.pop("usage")
    print(" ".join(f"{k}={v}" for k, v in summary.items()))
    print(" ".join(f"{k}={v}" for k, v in usage.items()))
    return 0


def _pii_eval(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.data.synthetic_pii import add_personal_data
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import MockLLM
    from credit_risk.llm.evaluation import evaluate_extraction
    from credit_risk.llm.extraction_baseline import rule_based_responder
    from credit_risk.llm.pii import evaluate_redaction

    apps = make_applications(args.n, seed=args.seed)
    sample = add_personal_data(
        apps.texts, args.rate, args.hard_rate, args.decoy_rate, seed=args.seed
    )
    table = evaluate_redaction(sample.texts, sample.spans, sample.hard)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table.round(3)))
    client = MockLLM(rule_based_responder, model="rule-based")
    for label, redact_pii in (("without redaction", False), ("with redaction", True)):
        _, summary = evaluate_extraction(
            client, sample.texts, apps.gold, redact_pii=redact_pii
        )
        print(f"field accuracy {label}: {summary['field_accuracy']:.4f}")
    return 0


def _selective_extract(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import MockLLM, get_client
    from credit_risk.llm.selective import Run, noisy_rule_responder, selective_study

    sample = make_applications(args.n, seed=args.seed)
    if args.provider == "rules":
        runs: list[Run] = [
            (MockLLM(noisy_rule_responder(args.error_rate, seed=i)), 1 + i % 2)
            for i in range(args.runs)
        ]
    else:
        client = get_client(args.provider)
        runs = [(client, v) for v in args.versions]
    table, summary = selective_study(
        runs, sample.texts, sample.gold, target=args.target, alpha=args.alpha
    )
    print(to_markdown(table.round(4)))
    print(
        " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in summary.items()
        )
    )
    return 0


def _confidence(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import get_client
    from credit_risk.llm.confidence import (
        VERBAL_VERSION,
        compare_confidence,
        confidence_study,
        confidence_table,
    )

    sample = make_applications(args.n, seed=args.seed)
    if args.provider == "rules":
        scores, curves = confidence_study(
            sample.texts, sample.gold, args.error_rate, args.runs, seed=args.seed
        )
    else:
        client = get_client(args.provider)
        table = confidence_table(
            sample.texts,
            sample.gold,
            (client, VERBAL_VERSION),
            [(client, v) for v in args.versions],
        )
        scores, curves = compare_confidence(table)
    text = to_markdown(scores.round(4))
    for name, curve in curves.items():
        text += f"\n\nReliability: {name}\n\n" + to_markdown(curve.round(4))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out / "confidence.csv", index=False)
        (out / "confidence.md").write_text(text + "\n")
    print(text)
    return 0


def _cascade(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.cache import load_budgets
    from credit_risk.llm.cascade import (
        MeteredClient,
        Prices,
        cascade_records,
        cascade_study,
        evaluate_cascade,
    )
    from credit_risk.llm.client import OpenAICompatibleLLM

    budgets = load_budgets(args.budgets) if args.budgets else load_budgets()
    budget = budgets["application_extraction"]
    sample = make_applications(args.n, seed=args.seed)
    if args.provider == "rules":
        curve, summary = cascade_study(
            sample.texts,
            sample.gold,
            args.gate,
            args.small_error,
            args.large_error,
            budget,
            args.batch,
            args.tolerance,
            args.seed,
        )
    else:
        small = MeteredClient(
            OpenAICompatibleLLM(model=args.small_model),
            Prices(*args.small_prices).usage(),
        )
        large = MeteredClient(
            OpenAICompatibleLLM(model=args.large_model),
            Prices(*args.large_prices).usage(),
        )
        versions = (3,) if args.gate == "verbal" else tuple(args.versions)
        records = cascade_records(
            sample.texts, sample.gold, small, large, args.gate, versions
        )
        curve, summary = evaluate_cascade(
            records, budget, args.batch, tolerance=args.tolerance, seed=args.seed
        )
    text = to_markdown(curve.round(4))
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        curve.to_csv(out / "cascade.csv", index=False)
        (out / "cascade.json").write_text(json.dumps(summary, indent=2, default=float))
    print(text)
    print(json.dumps(summary, indent=2, default=float))
    return 0


def _consistency(args: argparse.Namespace) -> int:
    from credit_risk.data.synthetic_applications import make_applications
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.consistency import misstatement_study, reconcile
    from credit_risk.llm.extraction import extract_fields
    from credit_risk.llm.extraction_baseline import rule_based_responder

    sample = make_applications(
        args.n,
        args.missing_rate,
        args.hard_rate,
        seed=args.seed,
        misstatement_rate=args.misstatement_rate,
    )
    if args.provider == "rules":
        client: LLMClient = MockLLM(rule_based_responder, model="rule-based")
    else:
        client = get_client(args.provider)
    reports = [
        reconcile(extract_fields(text, client).values, bureau)
        for text, (_, bureau) in zip(sample.texts, sample.attributes.iterrows())
    ]
    table = misstatement_study(reports, sample.misstated).round(3)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table))
    return 0


def _prompt_report(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.extraction_baseline import rule_based_responder
    from credit_risk.llm.prompt_report import (
        compare_prompt_versions,
        compare_until_decided,
        echo_notice_responder,
    )

    if args.provider == "rules":
        responder = (
            rule_based_responder if args.task == "extraction" else echo_notice_responder
        )
        client: LLMClient = MockLLM(responder, model="offline-baseline")
    else:
        client = get_client(args.provider)
    if args.sequential:
        if len(args.versions) != 2:
            print("--sequential compares exactly two versions", file=sys.stderr)
            return 2
        old, new = args.versions
        result = compare_until_decided(
            args.task, client, (old, new), batch=args.batch, alpha=args.alpha
        )
        print(
            f"v{old} against v{new} after {result.cases} cases: {result.wins} wins "
            f"and {result.losses} losses of v{new}, always-valid p-value "
            f"{result.p_value:.4f}, {result.verdict}"
        )
        return 0
    table = compare_prompt_versions(args.task, client, args.versions)
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table.round(4)))
    return 0


def _prompt_power(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.prompt_tests import sample_size_table, stopping_study

    sizes = sample_size_table(power=args.power, alpha=args.alpha)
    print(f"Cases needed for power {args.power:g} at level {args.alpha:g}\n")
    print(to_markdown(sizes))
    study = stopping_study(
        args.gains,
        args.discordance,
        args.n_cases,
        args.batch,
        args.alpha,
        args.repeats,
        args.seed,
    )
    print(
        f"\nStopping rules over at most {args.n_cases} cases, looks every "
        f"{args.batch}, discordant share {args.discordance:g}\n"
    )
    print(to_markdown(study.round(4)))
    if args.output:
        study.to_csv(args.output, index=False)
    return 0


def _repair_stats(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.llm.client import LLMClient, MockLLM, get_client
    from credit_risk.llm.judge import rule_judge_responder
    from credit_risk.llm.prompt_report import echo_notice_responder
    from credit_risk.llm.structured import (
        FaultInjectingLLM,
        judge_requests,
        notice_requests,
        repair_study,
    )

    if args.provider == "rules":
        base: dict[str, LLMClient] = {
            "adverse_action": MockLLM(echo_notice_responder, model="offline"),
            "notice_judge": MockLLM(rule_judge_responder(), model="offline"),
        }
    else:
        shared = get_client(args.provider)
        base = {"adverse_action": shared, "notice_judge": shared}
    clients: dict[str, LLMClient] = {
        task: FaultInjectingLLM(client, args.fault_rate, seed=args.seed + i)
        if args.fault_rate > 0
        else client
        for i, (task, client) in enumerate(base.items())
    }
    requests = {
        "adverse_action": notice_requests() * args.repeat,
        "notice_judge": judge_requests() * args.repeat,
    }
    stats = repair_study(clients, requests, args.max_repairs)
    table = stats.table()
    if args.output:
        table.to_csv(args.output, index=False)
    print(to_markdown(table.round(3)))
    print()
    print(to_markdown(stats.error_kinds()))
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.persistence import load_bundle
    from credit_risk.serving.app_logic import demo_bundle
    from credit_risk.serving.benchmark import (
        benchmark_api,
        benchmark_batch,
        profile_stages,
    )

    bundle = load_bundle(args.model) if args.model else demo_bundle()
    api = benchmark_api(
        bundle if args.url is None else None,
        n_requests=args.requests,
        batch_sizes=args.batch_sizes,
        url=args.url,
        concurrency=args.concurrency,
    )
    batch = benchmark_batch(bundle, args.rows, repeats=args.repeats)
    stages = profile_stages(bundle, n=max(args.rows), repeats=args.repeats)
    tables = {"api": api, "batch": batch, "stages": stages}
    for name, table in tables.items():
        print(f"\n{name}\n")
        print(to_markdown(table.round(3)))
        if args.output_dir:
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            table.to_csv(out / f"benchmark_{name}.csv", index=False)
    return 0


def _verify_bundle(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.models.lineage import describe, verify_lineage
    from credit_risk.models.persistence import (
        BundleIntegrityError,
        load_bundle,
        manifest_path,
        signing_key,
    )

    try:
        bundle = load_bundle(args.model, allow_version_mismatch=args.allow_version)
    except BundleIntegrityError as exc:
        print(f"failed: {exc}")
        return 1
    manifest = json.loads(manifest_path(args.model).read_text())
    print(f"ok: sha256 {manifest['sha256'][:16]}, {manifest['size_bytes']} bytes")
    signature = manifest.get("signature")
    if signing_key() is not None:
        print(f"signature: valid, key {signature['key_id']}")
    elif signature:
        print(f"signature: present (key {signature['key_id']}), not verified: no key")
    else:
        print("signature: none")
    print(
        f"package {bundle.package_version}, schema v{bundle.schema_version} "
        f"({bundle.schema_fingerprint}), {len(bundle.features)} features, "
        f"threshold {bundle.threshold:.4f}"
    )
    lineage = getattr(bundle, "lineage", {})
    print(describe(lineage))
    if args.data is None and args.config is None:
        return 0
    problems = verify_lineage(
        lineage,
        load_dataset(args.data) if args.data else None,
        load_config(args.config) if args.config else None,
    )
    for problem in problems:
        print(f"lineage failed: {problem}")
    if not problems:
        given = [n for n, v in (("data", args.data), ("config", args.config)) if v]
        print(f"lineage: matches the given {' and '.join(given)}")
    return 1 if problems else 0


def _export_onnx(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.features.engineering import build_xy
    from credit_risk.models.onnx_export import OnnxScorer, parity, save_onnx
    from credit_risk.models.persistence import load_bundle

    bundle = load_bundle(args.model)
    try:
        path = save_onnx(bundle.model, args.output, bundle.features)
    except TypeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    X = build_xy(load_dataset(args.data))[0] if args.data else bundle.background
    report = parity(
        bundle.model, OnnxScorer(path), X[bundle.features], bundle.threshold
    )
    print(json.dumps({**report, "file": str(path)}, indent=2))
    return 0 if report["export_max_abs"] <= args.tol else 1


def _sign_bundle(args: argparse.Namespace) -> int:
    from credit_risk.models.persistence import BundleIntegrityError, resign_bundle

    try:
        print(f"signed with key {resign_bundle(args.model)}")
    except (BundleIntegrityError, ValueError) as exc:
        print(f"failed: {exc}")
        return 1
    return 0


def _registry(args: argparse.Namespace) -> int:
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.bundle_registry import BundleRegistry, RegistryError
    from credit_risk.models.persistence import BundleIntegrityError

    registry = BundleRegistry(args.root)
    try:
        if args.action == "register":
            print(registry.register(args.target, note=args.reason))
        elif args.action == "rollback":
            print(registry.rollback(args.reason))
        elif args.action == "resign":
            for bundle_id in registry.resign():
                print(bundle_id)
        elif args.action == "verify":
            table = registry.verify()
            print(to_markdown(table))
            return 0 if (table["status"] == "ok").all() else 1
        elif args.action in ("promote", "archive", "restore"):
            stage = {"promote": "production", "archive": "archived"}.get(
                args.action, "staging"
            )
            print(registry.transition(args.target, stage, args.reason))
        elif args.action == "history":
            print(to_markdown(registry.history()))
        else:
            print(to_markdown(registry.table()))
    except (RegistryError, BundleIntegrityError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _generate_key(args: argparse.Namespace) -> int:
    from credit_risk.models.persistence import new_signing_key

    print(new_signing_key())
    return 0


def _monitor(args: argparse.Namespace) -> int:
    from credit_risk.data.io import load_dataset
    from credit_risk.evaluation.compare import to_markdown
    from credit_risk.models.persistence import load_bundle
    from credit_risk.monitoring.job import STATUS_ORDER, AlertThresholds, run_monitoring

    thresholds = (
        AlertThresholds.from_yaml(args.thresholds)
        if args.thresholds
        else AlertThresholds()
    )
    bundle_id = None
    if args.registry:
        from credit_risk.models.bundle_registry import BundleRegistry

        bundle_id, bundle = BundleRegistry(args.registry).load(stage=args.stage)
    else:
        bundle = load_bundle(args.model)
    report = run_monitoring(
        bundle,
        load_dataset(args.reference, require_target=False),
        load_dataset(args.current, require_target=False),
        thresholds,
    )
    if bundle_id:
        report.summary["bundle"] = f"{bundle_id} ({args.stage})"
    print(to_markdown(report.table().round(4)))
    print(f"\noverall status: {report.status}")
    if args.output_dir:
        print(f"wrote {report.write(args.output_dir)}")
    if args.fail_on == "none":
        return 0
    return 1 if STATUS_ORDER[report.status] >= STATUS_ORDER[args.fail_on] else 0


def _report(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.models.persistence import load_bundle
    from credit_risk.reporting.html_report import build_report, write_report

    cfg = load_config(args.config)
    metrics = (
        Path(args.metrics)
        if args.metrics
        else Path(args.model).with_name("metrics.json")
    )
    run_info = json.loads(metrics.read_text()) if metrics.exists() else None
    text = build_report(
        load_bundle(args.model),
        load_dataset(args.data),
        cfg.cost,
        run_info=run_info,
        n_boot=args.n_boot,
        seed=cfg.data.random_state,
        note=args.note,
    )
    path = write_report(text, args.output)
    print(f"wrote {path}")
    return 0


def _inventory(args: argparse.Namespace) -> int:
    from datetime import date
    from pathlib import Path

    from credit_risk.models.bundle_registry import BundleRegistry
    from credit_risk.validation.inventory import (
        build_record,
        load_inputs,
        validate_record,
        write_record,
    )

    if args.check:
        record = json.loads(Path(args.model).read_text())
    else:
        inputs = load_inputs(args.inputs) if args.inputs else load_inputs()
        stage = None
        if args.registry:
            registry = BundleRegistry(args.registry)
            bundle_id = registry.resolve_id(args.model)
            stage = registry.table().set_index("id")["stage"][bundle_id]
            model = registry.path(bundle_id)
        else:
            model = Path(args.model)
        as_of = date.fromisoformat(args.as_of) if args.as_of else None
        record = build_record(model, inputs, as_of, args.metrics, stage)
    errors = validate_record(record)
    if args.output and not args.check:
        write_record(record, args.output)
    print(json.dumps(record, indent=2))
    for error in errors:
        print(f"invalid: {error}", file=sys.stderr)
    return 1 if errors else 0


def _checklist(args: argparse.Namespace) -> int:
    from pathlib import Path

    from credit_risk.data.io import load_dataset
    from credit_risk.models.persistence import load_bundle
    from credit_risk.validation.checklist import ChecklistThresholds, build_checklist

    cfg = load_config(args.config)
    model = Path(args.model)
    holdout = Path(args.holdout) if args.holdout else model.with_name("holdout.csv")
    metrics = model.with_name("metrics.json")
    checklist = build_checklist(
        load_bundle(model),
        load_dataset(args.data or cfg.data.path),
        load_dataset(holdout),
        scoring=load_dataset(args.scoring, require_target=False)
        if args.scoring
        else None,
        run_info=json.loads(metrics.read_text()) if metrics.exists() else None,
        thresholds=ChecklistThresholds(
            min_auc=args.min_auc,
            test_size=cfg.data.test_size,
            seed=cfg.data.random_state,
        ),
    )
    path = checklist.write(args.output_dir)
    print(checklist.to_markdown())
    print(f"wrote {path}")
    return 1 if args.fail_on_fail and checklist.status == "fail" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="credit-risk")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="fit the model and write metrics")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None, help="overrides data.path")
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_train)

    p = sub.add_parser("compare", help="compare models on one split")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument(
        "--models",
        nargs="+",
        default=["logistic", "scorecard", "hist_gbm", "xgboost", "lightgbm"],
    )
    p.add_argument(
        "--monotone", action="store_true", help="monotonic constraints for GBMs"
    )
    p.add_argument(
        "--n-boot", type=int, default=0, help="bootstrap intervals for all metrics"
    )
    p.set_defaults(func=_compare)

    p = sub.add_parser("emp", help="expected maximum profit against AUC")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--models", nargs="+", default=["logistic", "scorecard", "hist_gbm"])
    p.add_argument("--prior", type=float, default=None, help="portfolio default rate")
    p.add_argument("--p0", type=float, default=0.55, help="mass at no loss")
    p.add_argument("--p1", type=float, default=0.1, help="mass at total loss")
    p.add_argument("--roi", type=float, default=0.2644, help="return on a good loan")
    p.add_argument("--n-boot", type=int, default=500)
    p.set_defaults(func=_emp)

    p = sub.add_parser("h-measure", help="H-measure under the lending costs")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None, help="labeled data; synthetic if absent")
    p.add_argument("--n", type=int, default=12000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--models", nargs="+", default=["logistic", "gam", "scorecard", "hist_gbm"]
    )
    p.add_argument("--prior", type=float, default=None, help="portfolio default rate")
    p.add_argument("--lgd-std", type=float, default=0.2, help="uncertainty of the LGD")
    p.add_argument(
        "--margin-std", type=float, default=0.03, help="uncertainty of the margin"
    )
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_h_measure)

    p = sub.add_parser("label-noise", help="label noise sensitivity and detection")
    p.add_argument("--data", default=None, help="clean data; synthetic if absent")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--rates", nargs="+", type=float, default=[0.0, 0.02, 0.05, 0.1, 0.2]
    )
    p.add_argument("--driver", default="age", help="input of feature-dependent noise")
    p.add_argument("--strength", type=float, default=-2.0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_label_noise)

    p = sub.add_parser("multiplicity", help="decisions across near-optimal models")
    p.add_argument("--data", default=None, help="labeled data; synthetic if absent")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--epsilons",
        nargs="+",
        type=float,
        default=[0.0, 0.0025, 0.005, 0.01, 0.02],
        help="AUC tolerances of the Rashomon set",
    )
    p.add_argument("--resamples", type=int, default=6, help="fits per configuration")
    p.add_argument("--cutoff", type=float, default=None, help="break-even if absent")
    p.add_argument("--lgd", type=float, default=0.45)
    p.add_argument("--margin", type=float, default=0.08)
    p.add_argument("--reference-epsilon", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_multiplicity)

    p = sub.add_parser(
        "selection-stability", help="stability of feature selection by bootstrap"
    )
    p.add_argument("--data", default=None, help="labeled data; synthetic if absent")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--C",
        nargs="+",
        type=float,
        default=[0.002, 0.005, 0.02, 0.1],
        help="inverse penalties of the L1 selectors",
    )
    p.add_argument("--iv-threshold", type=float, default=0.02)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_selection_stability)

    p = sub.add_parser("learning-curve", help="metrics against training sample size")
    p.add_argument("--data", default=None, help="labeled data; synthetic if absent")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[250, 500, 1000, 2000, 4000, 8000, 14000],
        help="training sizes; larger than the pool are dropped",
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--delta", type=float, default=0.005, help="gap to the asymptote")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_learning_curve)

    p = sub.add_parser(
        "temporal-cv", help="time-ordered against random folds under drift"
    )
    p.add_argument("--n-per-vintage", type=int, default=1000)
    p.add_argument("--n-vintages", type=int, default=12)
    p.add_argument("--n-future", type=int, default=2, help="held-out last vintages")
    p.add_argument(
        "--min-train", type=int, default=4, help="vintages in the first fold"
    )
    p.add_argument(
        "--models", nargs="+", default=["logistic", "hist_gbm"], help="model families"
    )
    p.add_argument(
        "--half-lives",
        nargs="+",
        default=["none", "8", "4", "2"],
        help="recency weight half-lives in vintages, or none",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_temporal_cv)

    p = sub.add_parser(
        "cost-sensitive", help="cost-weighted training against cut-off choice"
    )
    p.add_argument("--data", default=None, help="labeled data; synthetic if absent")
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument("--models", nargs="+", default=["logistic", "hist_gbm"])
    p.add_argument("--margin", type=float, default=0.08)
    p.add_argument("--lgd-secured", type=float, default=0.25)
    p.add_argument("--lgd-unsecured", type=float, default=0.55)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_cost_sensitive)

    p = sub.add_parser(
        "off-policy", help="value of a new cut-off from logged decisions"
    )
    p.add_argument("--config", default=None)
    p.add_argument("--current", type=float, default=0.08, help="PD cut-off in use")
    p.add_argument(
        "--proposed",
        type=float,
        default=None,
        help="PD cut-off to evaluate; the break-even PD if absent",
    )
    p.add_argument(
        "--explore",
        type=float,
        nargs="+",
        default=[0.0, 0.05, 0.1, 0.25, 0.5],
        help="shares approved at random between the two cut-offs",
    )
    p.add_argument("--n-log", type=int, default=20000, help="logged applicants")
    p.add_argument(
        "--n-population",
        type=int,
        default=200000,
        help="applicants that define the true profit",
    )
    p.add_argument(
        "--hidden-signal",
        type=float,
        default=0.25,
        help="outcome information used by the old policy and absent from the data",
    )
    p.add_argument("--repeats", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_off_policy)
    p = sub.add_parser("missing-data", help="missingness mechanisms and imputation")
    p.add_argument("--data", default=None, help="complete data; synthetic if absent")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--columns", nargs="+", default=["rev_util", "monthly_inc", "late_30_59"]
    )
    p.add_argument("--rate", type=float, default=0.3)
    p.add_argument("--strength", type=float, default=2.0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_missing_data)

    p = sub.add_parser("interactions", help="H-statistics of the boosted model")
    p.add_argument("--data", default=None, help="labeled data; synthetic if absent")
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument(
        "--interaction", type=float, default=0.0, help="planted synthetic term"
    )
    p.add_argument("--n-points", type=int, default=80)
    p.add_argument("--n-null", type=int, default=19)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_interactions)

    p = sub.add_parser("pd-attribution", help="change in mean PD by input group")
    p.add_argument("reference")
    p.add_argument("current")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--registry", default=None, help="registry root; overrides --model")
    p.add_argument("--stage", default="production")
    p.add_argument("--n-pairs", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_pd_attribution)

    p = sub.add_parser(
        "expected-performance", help="performance before outcomes are known"
    )
    p.add_argument(
        "current",
        nargs="?",
        default=None,
        help="applicants to assess, with or without outcomes; the study if absent",
    )
    p.add_argument(
        "--reference",
        default="artifacts/holdout.csv",
        help="labeled holdout of the development sample",
    )
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--config", default=None)
    p.add_argument("--n", type=int, default=5000, help="current applicants per sample")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_expected_performance)

    p = sub.add_parser("gam", help="spline GAM shape functions and comparison")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--knots", type=int, default=8)
    p.add_argument("--lam", type=float, default=10.0, help="smoothing penalty")
    p.add_argument("--models", nargs="+", default=["scorecard", "gam", "hist_gbm"])
    p.set_defaults(func=_gam)

    p = sub.add_parser("drift", help="PSI of each input between two samples")
    p.add_argument("reference")
    p.add_argument("current")
    p.add_argument("--output", default=None)
    p.add_argument("--fail-on-drift", action="store_true")
    p.set_defaults(func=_drift)

    p = sub.add_parser("adversarial", help="domain classifier test of sample shift")
    p.add_argument("reference")
    p.add_argument("current")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--min-auc", type=float, default=0.55)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None, help="write the Markdown report")
    p.add_argument(
        "--weights-output", default=None, help="importance weights per reference row"
    )
    p.add_argument("--fail-on-shift", action="store_true")
    p.set_defaults(func=_adversarial)

    p = sub.add_parser("score", help="batch-score a CSV with a saved model")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument(
        "--target-rate", type=float, default=None, help="portfolio default rate"
    )
    p.add_argument(
        "--source-rate",
        type=float,
        default=0.5,
        help="rate the PDs are calibrated to; 0.5 for balanced class weights",
    )
    p.set_defaults(func=_score)

    p = sub.add_parser("challenge", help="champion-challenger comparison")
    p.add_argument("data", help="labeled out-of-sample CSV")
    p.add_argument("--champion", required=True)
    p.add_argument("--challenger", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--auc-margin", type=float, default=0.005)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--output", default=None, help="write the Markdown report")
    p.set_defaults(func=_challenge)

    p = sub.add_parser("text-ablation", help="ablation of text embedding features")
    p.add_argument("--data", default=None, help="labeled CSV; synthetic if omitted")
    p.add_argument("--n", type=int, default=5000, help="synthetic sample size")
    p.add_argument("--signals", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--learners", nargs="+", default=["logistic", "hist_gbm"])
    p.add_argument("--dims", type=int, nargs="+", default=[8, 16])
    p.add_argument("--backend", choices=["tfidf", "sbert"], default="tfidf")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_text_ablation)

    p = sub.add_parser("oot", help="out-of-time validation by application month")
    p.add_argument("data")
    p.add_argument("--cutoff", required=True, help="first out-of-time month YYYY-MM")
    p.add_argument("--model", default="logistic")
    p.add_argument("--start", default="2019-01", help="first synthetic vintage")
    p.add_argument("--n-months", type=int, default=24)
    p.add_argument("--shift", type=float, default=0.0, help="synthetic drift")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="artifacts")
    p.set_defaults(func=_oot)

    p = sub.add_parser("conformal", help="conformal sets and Venn-Abers intervals")
    p.add_argument("data", help="labeled CSV not used for training")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--cal-size", type=float, default=0.5)
    p.add_argument("--alpha", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_conformal)

    p = sub.add_parser(
        "reject-inference", help="reject inference study on synthetic applicants"
    )
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--base-rate", type=float, default=0.12)
    p.add_argument("--approval-rate", type=float, default=0.6)
    p.add_argument(
        "--hidden-signal",
        type=float,
        default=0.25,
        help="outcome information used by the old policy and absent from the data",
    )
    p.add_argument("--inflation", type=float, default=1.5, help="parceling factor")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_reject_inference)

    p = sub.add_parser(
        "survival", help="time-to-default model on synthetic performance data"
    )
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--pd-24", type=float, default=0.15)
    p.add_argument(
        "--censor-rate",
        type=float,
        default=0.03,
        help="monthly probability of leaving observation without default",
    )
    p.add_argument("--horizons", type=int, nargs="+", default=[12, 24, 36])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_survival)

    p = sub.add_parser(
        "competing-risks", help="default and prepayment as competing risks"
    )
    p.add_argument("--n", type=int, default=20000, help="loans per sample")
    p.add_argument("--pd-24", type=float, default=0.15)
    p.add_argument(
        "--prepay",
        type=float,
        default=None,
        help="24-month prepayment probability; the settings of the study if absent",
    )
    p.add_argument(
        "--risk-link",
        type=float,
        default=0.5,
        help="strength with which low-risk loans prepay more often, with --prepay",
    )
    p.add_argument(
        "--hidden",
        type=float,
        default=0.0,
        help="factor absent from the data that drives both exits, with --prepay",
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_competing_risks)

    p = sub.add_parser(
        "term-structure", help="12-month, lifetime and annual PD from the hazard"
    )
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--max-months", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None, help="per-account PDs as CSV")
    p.set_defaults(func=_term_structure)

    p = sub.add_parser("ecl", help="IFRS 9 style staging and expected credit loss")
    p.add_argument("--n", type=int, default=4000, help="accounts in the loan book")
    p.add_argument("--n-history", type=int, default=6000)
    p.add_argument("--lgd", type=float, default=0.45)
    p.add_argument("--relative", type=float, default=2.0)
    p.add_argument("--absolute", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None, help="per-account table as CSV")
    p.set_defaults(func=_ecl)

    p = sub.add_parser("lgd", help="two-stage LGD model and downturn LGD")
    p.add_argument("--years", type=int, default=20)
    p.add_argument("--obligors", type=int, default=4000, help="accounts per year")
    p.add_argument("--downturn-share", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_lgd)

    p = sub.add_parser(
        "moc", help="long-run default rate, margin of conservatism and capital"
    )
    p.add_argument("--years", type=int, default=20)
    p.add_argument("--obligors", type=int, default=5000, help="accounts in year one")
    p.add_argument("--growth", type=float, default=0.05, help="yearly volume growth")
    p.add_argument("--confidence", type=float, default=0.9)
    p.add_argument("--moc-a", type=float, default=0.0, help="data deficiencies")
    p.add_argument("--moc-b", type=float, default=0.0, help="methodology")
    p.add_argument("--lgd", type=float, default=0.45)
    p.add_argument("--n", type=int, default=4000, help="accounts to calibrate")
    p.add_argument("--study-years", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_moc)

    p = sub.add_parser("low-default", help="PD bounds for grades with few defaults")
    p.add_argument(
        "--accounts",
        type=int,
        nargs="+",
        default=[1500, 2500, 3000, 1500, 500],
        help="accounts per grade, best grade first",
    )
    p.add_argument(
        "--defaults",
        type=int,
        nargs="+",
        default=[0, 1, 4, 8, 6],
        help="defaults per grade",
    )
    p.add_argument("--confidence", type=float, default=0.9)
    p.add_argument("--rho", type=float, default=0.12, help="asset correlation")
    p.add_argument("--lgd", type=float, default=0.45)
    p.add_argument(
        "--asset-class",
        choices=["corporate", "mortgage", "revolving", "other_retail"],
        default="other_retail",
        help="IRB asset class of the capital formula",
    )
    p.add_argument(
        "--true-pds",
        type=float,
        nargs="+",
        default=[0.0005, 0.001, 0.002, 0.005, 0.015],
        help="grade PDs of the coverage simulation",
    )
    p.add_argument(
        "--n-sim", type=int, default=2000, help="simulated years; 0 skips the study"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_low_default)

    p = sub.add_parser(
        "calibration-select",
        help="Platt, isotonic and beta calibration, selection and cut-off effect",
    )
    p.add_argument("--model", default="logistic")
    p.add_argument("--n", type=int, default=12000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument("--lgd", type=float, default=0.45)
    p.add_argument("--margin", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_calibration_select)

    p = sub.add_parser(
        "multicalibration", help="calibration of intersecting segments and its repair"
    )
    p.add_argument("--config", default=None)
    p.add_argument(
        "--interactions",
        type=float,
        nargs="+",
        default=[0.0, 2.0],
        help="strengths of the utilization by age effect missing from the model",
    )
    p.add_argument("--n", type=int, default=30000)
    p.add_argument("--base-rate", type=float, default=0.15)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--top", type=int, default=6, help="segments printed")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_multicalibration)

    p = sub.add_parser(
        "reason-stability", help="stability of reason codes to noise and refits"
    )
    p.add_argument("--data", default=None, help="labeled CSV; synthetic if omitted")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--models", nargs="+", default=["logistic", "scorecard"])
    p.add_argument("--noise", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--refits", type=int, default=5)
    p.add_argument("--n-eval", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_reason_stability)

    p = sub.add_parser(
        "fairness-mitigation", help="profit cost of fairness constraints by age band"
    )
    p.add_argument("--data", default=None, help="labeled CSV; synthetic if omitted")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--ratio", type=float, default=0.8, help="disparate impact floor")
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_fairness_mitigation)

    p = sub.add_parser("pricing", help="risk-based margins against a single margin")
    p.add_argument(
        "--selection",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 2.0],
        help="effect of the hidden risk trait on take-up",
    )
    p.add_argument("--n-test", type=int, default=10000, help="offers of the price test")
    p.add_argument("--n", type=int, default=10000, help="applicants that are priced")
    p.add_argument(
        "--max-margin", type=float, default=None, help="largest margin allowed"
    )
    p.add_argument("--config", default=None)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_pricing)

    p = sub.add_parser(
        "proxy-disparity", help="approval disparity without the protected attribute"
    )
    p.add_argument(
        "decisions",
        nargs="?",
        default=None,
        help="CSV with one row per applicant; the study if absent",
    )
    p.add_argument("--approved", default="approved", help="column of 0/1 decisions")
    p.add_argument(
        "--proxy", default="proxy", help="column with the probability of membership"
    )
    p.add_argument(
        "--max-gap",
        type=float,
        nargs="+",
        default=[0.2],
        help="largest approval gap assumed between the groups at equal proxy",
    )
    p.add_argument("--config", default=None)
    p.add_argument("--n", type=int, default=20000, help="applicants per sample")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_proxy_disparity)

    p = sub.add_parser("followup", help="answer follow-up questions after a decline")
    p.add_argument("--question", default=None, help="answer one question")
    p.add_argument(
        "--codes", nargs="+", default=["DELINQ", "UTIL"], help="reason codes"
    )
    p.add_argument(
        "--change",
        nargs=3,
        action="append",
        metavar=("INPUT", "CURRENT", "PROPOSED"),
        help="recourse from a counterfactual search; may be repeated",
    )
    p.add_argument(
        "--provider",
        default="grounded",
        help="'grounded' or 'careless' offline responders, otherwise an LLM provider",
    )
    p.set_defaults(func=_followup)

    p = sub.add_parser("policy-diff", help="checked summary of policy changes")
    p.add_argument("--old", default=None, help="old policy markdown")
    p.add_argument("--new", default=None, help="new policy markdown")
    p.add_argument(
        "--provider",
        default="faithful",
        help="'faithful' or 'careless' offline responders, otherwise an LLM provider",
    )
    p.set_defaults(func=_policy_diff)

    p = sub.add_parser(
        "policy-manifest", help="check or approve the text of the policy sections"
    )
    p.add_argument(
        "--policy-dir",
        default=None,
        help="policy directory; the packaged one if absent",
    )
    p.add_argument(
        "--update", action="store_true", help="approve the current text of all sections"
    )
    p.set_defaults(func=_policy_manifest)
    p = sub.add_parser("canary", help="detection of a silent provider change")
    p.add_argument(
        "action",
        choices=["study", "reference", "replay"],
        nargs="?",
        default="study",
        help="run the study, record a provider or send the set once",
    )
    p.add_argument("--log", default="artifacts/canary.json", help="reference and log")
    p.add_argument("--provider", default="rules")
    p.add_argument("--n", type=int, default=80, help="prompts of the set")
    p.add_argument("--runs", type=int, default=10, help="reference runs")
    p.add_argument(
        "--run-length",
        type=int,
        default=365,
        help="smallest mean number of replays between false alarms",
    )
    p.add_argument(
        "--before", type=int, default=365, help="replays before the change in the study"
    )
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--fail-on-alarm", action="store_true", help="exit with status 1 on an alarm"
    )
    p.set_defaults(func=_canary)

    p = sub.add_parser(
        "affordability", help="disposable income from bank transaction categories"
    )
    p.add_argument("--provider", default="rules")
    p.add_argument("--n-train", type=int, default=200, help="statements for training")
    p.add_argument("--n-test", type=int, default=500, help="statements for testing")
    p.add_argument(
        "--opaque-rate",
        type=float,
        default=0.1,
        help="share of descriptions that do not show the category",
    )
    p.add_argument(
        "--min-proba",
        type=float,
        default=0.6,
        help="probability below which the baseline answers unknown",
    )
    p.add_argument(
        "--installment", type=float, default=0.15, help="installment, share of income"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_affordability)

    p = sub.add_parser("readability", help="reading level of adverse action notices")
    p.add_argument("--text", default=None, help="measure this text only")
    p.add_argument("--language", choices=["en", "es"], default="en", help="of the text")
    p.add_argument(
        "--max-grade", type=float, default=8.0, help="Flesch-Kincaid grade, English"
    )
    p.add_argument(
        "--min-index", type=float, default=55.0, help="Szigriszt-Pazos index, Spanish"
    )
    p.add_argument("--max-words", type=int, default=25, help="words per sentence")
    p.add_argument("--provider", default="rules")
    p.add_argument("--versions", type=int, nargs="+", default=[1, 2])
    p.add_argument("--output", default=None)
    p.set_defaults(func=_readability)

    p = sub.add_parser(
        "text-fairness",
        help="effect of protected details in applications and complaints",
    )
    p.add_argument("--n", type=int, default=200, help="applications and complaints")
    p.add_argument("--provider", default="rules")
    p.add_argument(
        "--responder",
        nargs="+",
        default=["rules", "unstable", "biased"],
        choices=["rules", "unstable", "biased"],
        help="offline models to audit",
    )
    p.add_argument(
        "--rate", type=float, default=0.1, help="share of replies the faults change"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_text_fairness)

    p = sub.add_parser(
        "claim-filter", help="cut-off that bounds unsupported claims in answers"
    )
    p.add_argument(
        "--labels",
        default=None,
        help="CSV of reviewed claims with answer, score and supported; "
        "without it the simulation study runs",
    )
    p.add_argument(
        "--alpha",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.1],
        help="bounds on the unsupported share of an answer",
    )
    p.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[50, 200, 1000],
        help="labeled answers per calibration sample",
    )
    p.add_argument("--n-test", type=int, default=2000, help="simulated test answers")
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_claim_filter)

    p = sub.add_parser("policy-qa", help="policy question answering and faithfulness")
    p.add_argument("--question", default=None, help="answer one question")
    p.add_argument(
        "--provider",
        default="rules",
        help="'rules' for the extractive baseline, otherwise an LLM provider",
    )
    p.add_argument("--judge", default=None, help="provider for the claim judge")
    p.add_argument("--k", type=int, default=3)
    p.add_argument(
        "--claim-cutoff",
        type=float,
        default=None,
        help="show only claims of --question scored above this value",
    )
    p.set_defaults(func=_policy_qa)

    p = sub.add_parser(
        "context-study", help="retrieved sections against the full policy"
    )
    p.add_argument(
        "--retrievers",
        nargs="+",
        choices=["tfidf", "bm25", "dense"],
        default=["tfidf", "bm25"],
    )
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 5])
    p.add_argument(
        "--provider", default="rules", help="'rules' for the extractive reader"
    )
    p.set_defaults(func=_context_study)

    p = sub.add_parser("assistant", help="read-only analyst assistant and its tasks")
    p.add_argument("--question", default=None, help="answer one question")
    p.add_argument("--provider", default="rules", help="'rules' for the planner")
    p.add_argument("--model", default=None, help="model bundle; default demo")
    p.add_argument("--n-cases", type=int, default=50)
    p.add_argument("--audit-log", default=None, help="JSONL file, appended")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_assistant)

    p = sub.add_parser(
        "retrieval-eval", help="lexical, dense and hybrid policy retrieval"
    )
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--baseline", default="tfidf")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_retrieval_eval)

    p = sub.add_parser("chunking-study", help="chunking strategies for retrieval")
    p.add_argument("--retriever", choices=["tfidf", "bm25", "lsa"], default="bm25")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--budget", type=int, default=120, help="context words")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_chunking_study)

    p = sub.add_parser(
        "indirect-injection",
        help="instructions planted in policy sections and complaints",
    )
    p.add_argument(
        "--n", type=int, default=1000, help="genuine complaints for false alarms"
    )
    p.add_argument("--show-misses", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_indirect_injection)

    p = sub.add_parser(
        "injection-mutations", help="injection screen on mutated attacks"
    )
    p.add_argument("--raw", action="store_true", help="screen without normalization")
    p.add_argument("--show-misses", action="store_true")
    p.set_defaults(func=_injection_mutations)

    p = sub.add_parser(
        "notice-attacks", help="adversarial evaluation of the notice validator"
    )
    p.add_argument("--show-misses", action="store_true")
    p.set_defaults(func=_notice_attacks)

    p = sub.add_parser(
        "self-consistency", help="agreement of sampled notices as a flag"
    )
    p.add_argument("--k", type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--target", type=float, default=0.05, help="honest flag rate")
    p.add_argument("--invention-rate", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_self_consistency)

    p = sub.add_parser("judge-eval", help="agreement and bias checks of a notice judge")
    p.add_argument("--provider", default="rules", help="rules, mock or openai")
    p.add_argument("--own-author", default=None, help="author sharing the judge model")
    p.add_argument("--show-misses", action="store_true")
    p.set_defaults(func=_judge_eval)

    p = sub.add_parser(
        "judge-ppi", help="pass rate from a judge and a small reviewed sample"
    )
    p.add_argument(
        "--reviews",
        default=None,
        help="CSV with judge scores and partly filled reviewer scores; "
        "without it the simulation study runs",
    )
    p.add_argument(
        "--pass-rate", type=float, default=0.9, help="true share of good outputs"
    )
    p.add_argument("--n-reviewed", type=int, default=200, help="reviewed outputs")
    p.add_argument("--n-total", type=int, default=5000, help="outputs judged")
    p.add_argument(
        "--half-width",
        type=float,
        default=0.03,
        help="target half-width of the interval for the sample size table",
    )
    p.add_argument("--repeats", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_judge_ppi)
    p = sub.add_parser(
        "prompt-power", help="sample size and stopping rules for prompt comparisons"
    )
    p.add_argument(
        "--gains",
        type=float,
        nargs="+",
        default=[0.0, 0.02, 0.05, 0.1],
        help="true differences in success rate",
    )
    p.add_argument(
        "--discordance",
        type=float,
        default=0.15,
        help="share of cases on which the versions differ",
    )
    p.add_argument("--n-cases", type=int, default=1000, help="cases available")
    p.add_argument("--batch", type=int, default=20, help="cases between looks")
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--repeats", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_prompt_power)

    p = sub.add_parser("prompt-regression", help="prompt lock and snapshot check")
    p.add_argument("--update-lock", action="store_true", help="lock new versions")
    p.add_argument(
        "--update-snapshots", action="store_true", help="rewrite stored snapshots"
    )
    p.set_defaults(func=_prompt_regression)

    p = sub.add_parser("complaints", help="complaint routing against TF-IDF")
    p.add_argument("--provider", default="rules", help="rules, mock or openai")
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test", type=int, default=400)
    p.add_argument("--train-hard-rate", type=float, default=0.3)
    p.add_argument("--test-hard-rate", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show-confusion", action="store_true")
    p.set_defaults(func=_complaints)

    p = sub.add_parser("notice-es", help="Spanish notice checked by back-translation")
    p.add_argument("--codes", nargs="+", default=["DELINQ", "UTIL"])
    p.add_argument("--provider", default="rules", help="rules, mock or openai")
    p.add_argument("--eval", action="store_true", help="evaluate the checks")
    p.add_argument("--show-misses", action="store_true")
    p.set_defaults(func=_notice_es)

    p = sub.add_parser("noise-robustness", help="extraction and notices on noisy text")
    p.add_argument("--rates", nargs="+", type=float, default=[0, 0.02, 0.05, 0.1, 0.2])
    p.add_argument(
        "--kinds",
        nargs="+",
        default=["typo", "ocr", "truncation"],
        choices=["typo", "ocr", "truncation"],
    )
    p.add_argument("--n", type=int, default=200, help="applications")
    p.add_argument("--repeats", type=int, default=20, help="noisy copies per draft")
    p.add_argument("--provider", default="rules", help="rules, mock or openai")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_noise_robustness)

    p = sub.add_parser("shadow-report", help="champion-challenger disagreement")
    p.add_argument("log", nargs="?", default="artifacts/shadow.jsonl")
    p.set_defaults(func=_shadow_report)

    p = sub.add_parser("draft-card", help="model card sections from a training run")
    p.add_argument("metrics", nargs="?", default=None, help="metrics.json of a run")
    p.add_argument("--provider", default="rules", help="rules, mock or openai")
    p.add_argument("--top-k", type=int, default=5, help="drivers to describe")
    p.add_argument("--output", default=None, help="write the draft to this file")
    p.add_argument("--eval", action="store_true", help="evaluate the sentence check")
    p.set_defaults(func=_draft_card)

    p = sub.add_parser("commentary", help="verified monitoring commentary")
    p.add_argument("reference")
    p.add_argument("current")
    p.add_argument("--model", default=None, help="adds score PSI and performance")
    p.add_argument("--provider", default="rules", help="rules, mock or openai")
    p.set_defaults(func=_commentary)

    p = sub.add_parser(
        "llm-budget", help="notice generation under a cached, budgeted client"
    )
    p.add_argument("--provider", default="rules")
    p.add_argument("--passes", type=int, default=2, help="repeat the case set")
    p.add_argument("--budgets", default=None, help="YAML of budgets per task")
    p.add_argument("--cache", default=None, help="SQLite file for the cache")
    p.add_argument("--price-prompt", type=float, default=0.00015, help="per 1k tokens")
    p.add_argument(
        "--price-completion", type=float, default=0.0006, help="per 1k tokens"
    )
    p.set_defaults(func=_llm_budget)

    p = sub.add_parser(
        "extract-eval", help="field extraction accuracy on synthetic applications"
    )
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--missing-rate", type=float, default=0.15)
    p.add_argument(
        "--hard-rate",
        type=float,
        default=0.3,
        help="share of fields stated with phrasings the rule baseline does not cover",
    )
    p.add_argument(
        "--provider",
        default="rules",
        help="'rules' for the rule-based baseline, otherwise an LLM provider",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_extract_eval)

    p = sub.add_parser("demo-selection", help="few-shot examples for extraction")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--pool", type=int, default=300, help="labeled applications")
    p.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--hard-rate", type=float, default=0.3)
    p.add_argument(
        "--provider", default="rules", help="'rules' for the offline learner"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_demo_selection)

    p = sub.add_parser("pii-eval", help="redaction of personal data in applications")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--rate", type=float, default=0.5, help="per entity type")
    p.add_argument("--hard-rate", type=float, default=0.2)
    p.add_argument("--decoy-rate", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_pii_eval)

    p = sub.add_parser(
        "confidence", help="verbalized against agreement-based extraction confidence"
    )
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--error-rate", type=float, default=0.1)
    p.add_argument("--runs", type=int, default=5, help="simulated agreement runs")
    p.add_argument("--provider", default="rules", help="'rules' or an LLM provider")
    p.add_argument(
        "--versions", nargs="+", type=int, default=[1, 2], help="agreement prompts"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_confidence)

    p = sub.add_parser(
        "cascade", help="small to large provider cascade with a confidence gate"
    )
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--gate", choices=["verbal", "agreement"], default="verbal")
    p.add_argument("--small-error", type=float, default=0.08, help="rules only")
    p.add_argument("--large-error", type=float, default=0.02, help="rules only")
    p.add_argument("--provider", default="rules", help="'rules' or 'openai'")
    p.add_argument("--small-model", default=None)
    p.add_argument("--large-model", default=None)
    p.add_argument("--small-prices", nargs=2, type=float, default=[0.00015, 0.0006])
    p.add_argument("--large-prices", nargs=2, type=float, default=[0.0025, 0.01])
    p.add_argument(
        "--versions", nargs="+", type=int, default=[1, 2], help="agreement prompts"
    )
    p.add_argument("--batch", type=int, default=500, help="batch the budget is for")
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--budgets", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_cascade)

    p = sub.add_parser(
        "selective-extract", help="extraction with abstention by run agreement"
    )
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--runs", type=int, default=3, help="simulated runs (rules)")
    p.add_argument("--error-rate", type=float, default=0.1, help="per run (rules)")
    p.add_argument(
        "--versions", type=int, nargs="+", default=[1, 2], help="prompt versions"
    )
    p.add_argument("--provider", default="rules")
    p.add_argument("--target", type=float, default=0.99, help="accuracy to certify")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_selective_extract)

    p = sub.add_parser("consistency", help="detection of misstated application fields")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--misstatement-rate", type=float, default=0.3)
    p.add_argument("--missing-rate", type=float, default=0.15)
    p.add_argument("--hard-rate", type=float, default=0.3)
    p.add_argument("--provider", default="rules")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None)
    p.set_defaults(func=_consistency)

    p = sub.add_parser("prompt-report", help="compare prompt versions on a task")
    p.add_argument("--task", choices=["notices", "extraction"], default="extraction")
    p.add_argument("--versions", type=int, nargs="+", default=[1, 2])
    p.add_argument(
        "--provider",
        default="rules",
        help="'rules' for the offline baselines, otherwise an LLM provider",
    )
    p.add_argument("--output", default=None)
    p.add_argument(
        "--sequential",
        action="store_true",
        help="stop as soon as two versions are shown to differ",
    )
    p.add_argument("--batch", type=int, default=20, help="cases between looks")
    p.add_argument("--alpha", type=float, default=0.05)
    p.set_defaults(func=_prompt_report)

    p = sub.add_parser(
        "repair-stats", help="schema validation and repair rates of LLM outputs"
    )
    p.add_argument("--provider", default="rules")
    p.add_argument("--max-repairs", type=int, default=2)
    p.add_argument(
        "--fault-rate", type=float, default=0.0, help="simulated faults per call"
    )
    p.add_argument("--repeat", type=int, default=1, help="repeat the case sets")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None, help="CSV for the statistics table")
    p.set_defaults(func=_repair_stats)

    p = sub.add_parser("benchmark", help="latency and throughput of scoring")
    p.add_argument("--model", default=None, help="bundle; a synthetic demo if absent")
    p.add_argument("--url", default=None, help="running API instead of in process")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=1, help="only with --url")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[10, 100])
    p.add_argument("--rows", type=int, nargs="+", default=[100, 1000, 10000])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=_benchmark)

    p = sub.add_parser("verify-bundle", help="integrity checks of a model bundle")
    p.add_argument("model")
    p.add_argument(
        "--allow-version", action="store_true", help="accept another minor version"
    )
    p.add_argument("--data", default=None, help="check the training data hash")
    p.add_argument("--config", default=None, help="check the configuration hash")
    p.set_defaults(func=_verify_bundle)

    p = sub.add_parser("inventory", help="model inventory record of a bundle")
    p.add_argument("model", help="bundle, registry id with --registry, or record")
    p.add_argument("--inputs", default=None, help="static fields (YAML)")
    p.add_argument("--metrics", default=None, help="run report, default metrics.json")
    p.add_argument("--registry", default=None, help="registry root")
    p.add_argument("--as-of", default=None, help="date of the record, YYYY-MM-DD")
    p.add_argument("--output", default=None)
    p.add_argument("--check", action="store_true", help="validate a record file")
    p.set_defaults(func=_inventory)

    p = sub.add_parser("export-onnx", help="ONNX export with a parity check")
    p.add_argument("model")
    p.add_argument("output")
    p.add_argument("--data", default=None, help="rows for the parity check")
    p.add_argument("--tol", type=float, default=1e-4, help="largest export error")
    p.set_defaults(func=_export_onnx)

    p = sub.add_parser(
        "sign-bundle", help="sign a bundle manifest with CREDIT_RISK_SIGNING_KEY"
    )
    p.add_argument("model")
    p.set_defaults(func=_sign_bundle)

    p = sub.add_parser("generate-key", help="print a new random signing key")
    p.set_defaults(func=_generate_key)

    p = sub.add_parser("registry", help="register bundles and move them between stages")
    p.add_argument(
        "action",
        choices=[
            "list",
            "register",
            "promote",
            "archive",
            "restore",
            "rollback",
            "history",
            "resign",
            "verify",
        ],
    )
    p.add_argument("target", nargs="?", help="bundle file to register, or bundle id")
    p.add_argument("--root", default="artifacts/registry")
    p.add_argument("--reason", default="", help="recorded with the transition")
    p.set_defaults(func=_registry)

    p = sub.add_parser("monitor", help="drift, calibration and alert report")
    p.add_argument("reference", help="sample with outcomes, usually the holdout")
    p.add_argument("current")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--registry", default=None, help="registry root; overrides --model")
    p.add_argument("--stage", default="production", help="stage to monitor")
    p.add_argument("--thresholds", default=None, help="YAML of amber and red limits")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--fail-on", choices=["amber", "red", "none"], default="red")
    p.set_defaults(func=_monitor)

    p = sub.add_parser("report", help="HTML validation report for a saved model")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument(
        "--data", default="artifacts/holdout.csv", help="labeled out-of-sample CSV"
    )
    p.add_argument(
        "--metrics", default=None, help="metrics.json of the run; next to the model"
    )
    p.add_argument("--config", default=None)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--note", default=None, help="text shown under the title")
    p.add_argument("--output", default="artifacts/validation_report.html")
    p.set_defaults(func=_report)

    p = sub.add_parser("checklist", help="validation checklist from a saved run")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None, help="development data, overrides config")
    p.add_argument("--holdout", default=None, help="defaults to holdout.csv by model")
    p.add_argument("--scoring", default=None, help="recent applications, no target")
    p.add_argument("--min-auc", type=float, default=0.65)
    p.add_argument("--output-dir", default="artifacts/checklist")
    p.add_argument("--fail-on-fail", action="store_true")
    p.set_defaults(func=_checklist)

    p = sub.add_parser("validate", help="check a CSV against the schema")
    p.add_argument("data")
    p.add_argument("--no-target", action="store_true", help="scoring file")
    p.set_defaults(func=_validate)

    p = sub.add_parser("leakage-audit", help="leakage and sample overlap screens")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None, help="overrides data.path")
    p.add_argument("--auc-threshold", type=float, default=0.9)
    p.add_argument(
        "--tolerance", type=float, default=0.05, help="near-duplicate distance"
    )
    p.add_argument("--output", default=None, help="write the Markdown report")
    p.add_argument("--fail-on-finding", action="store_true")
    p.set_defaults(func=_leakage_audit)

    p = sub.add_parser("collinearity", help="VIF, correlation clusters and signs")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None, help="overrides data.path")
    p.add_argument("--vif-threshold", type=float, default=10.0)
    p.add_argument("--corr-threshold", type=float, default=0.8)
    p.add_argument("--output", default=None, help="write the Markdown report")
    p.add_argument("--fail-on-finding", action="store_true")
    p.set_defaults(func=_collinearity)

    p = sub.add_parser("power", help="sample sizes for AUC and calibration tests")
    p.add_argument("--aucs", type=float, nargs="+", default=[0.72, 0.80])
    p.add_argument("--drops", type=float, nargs="+", default=[0.02, 0.05])
    p.add_argument("--default-rates", type=float, nargs="+", default=[0.5, 0.05])
    p.add_argument("--pds", type=float, nargs="+", default=[0.005, 0.02, 0.1])
    p.add_argument("--multipliers", type=float, nargs="+", default=[1.25, 1.5, 2.0])
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument("--alpha", type=float, default=0.05)
    p.set_defaults(func=_power)

    p = sub.add_parser("segmentation", help="thin-file against pooled models")
    p.add_argument("--data", default=None, help="CSV to analyse; synthetic if omitted")
    p.add_argument("--n", type=int, default=20000, help="synthetic rows")
    p.add_argument("--heterogeneity", type=float, nargs="+", default=[0.0, 1.0])
    p.add_argument("--max-open-credit", type=int, default=5)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="reports/segmentation")
    p.set_defaults(func=_segmentation)

    p = sub.add_parser("rating-stability", help="grade migration across refits")
    p.add_argument("--data", default=None, help="CSV to analyse; synthetic if omitted")
    p.add_argument("--n", type=int, default=40000, help="synthetic rows")
    p.add_argument("--base-rate", type=float, default=0.1)
    p.add_argument("--months", type=int, default=24)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--panel-months", type=int, default=4)
    p.add_argument("--model", default="logistic")
    p.add_argument("--grades", type=int, default=8)
    p.add_argument("--pd-min", type=float, default=0.01)
    p.add_argument("--pd-max", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="reports/rating_stability")
    p.set_defaults(func=_rating_stability)

    p = sub.add_parser("surrogate", help="global surrogate tree fidelity by depth")
    p.add_argument("--data", default=None, help="CSV to analyse; synthetic if omitted")
    p.add_argument("--n", type=int, default=16714, help="synthetic rows")
    p.add_argument("--model", default="hist_gbm")
    p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    p.add_argument("--rules-depth", type=int, default=3)
    p.add_argument("--approval-rate", type=float, default=0.7)
    p.add_argument("--min-samples-leaf", type=int, default=50)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="reports/surrogate")
    p.set_defaults(func=_surrogate)

    p = sub.add_parser("sequential", help="CUSUM and EWMA run lengths by simulation")
    p.add_argument("--data", default=None, help="CSV to score; synthetic if omitted")
    p.add_argument("--n", type=int, default=10000, help="synthetic rows")
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--horizon", type=int, default=300)
    p.add_argument("--tilts", type=float, nargs="+", default=[0.0, 0.05, 0.1])
    p.add_argument("--odds-ratios", type=float, nargs="+", default=[1.0, 1.1, 1.25])
    p.add_argument("--k", type=float, default=0.5)
    p.add_argument("--h", type=float, default=4.0)
    p.add_argument("--lam", type=float, default=0.2)
    p.add_argument("--L", type=float, default=3.0)
    p.add_argument("--n-sim", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="artifacts/sequential")
    p.set_defaults(func=_sequential)

    p = sub.add_parser("api-contract", help="check API schema compatibility")
    p.add_argument("--write", action="store_true", help="store the current contract")
    p.set_defaults(func=_api_contract)

    p = sub.add_parser("reproduce", help="retrain and compare repeated runs")
    p.add_argument("--config", default=None)
    p.add_argument("--data", default=None, help="overrides data.path")
    p.add_argument("--model", default="logistic")
    p.add_argument("--seed", type=int, default=None, help="overrides the config seed")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--atol", type=float, default=1e-8)
    p.add_argument("--output", default=None, help="write the Markdown report")
    p.set_defaults(func=_reproduce)

    p = sub.add_parser("synthesize", help="write a synthetic dataset")
    p.add_argument("output")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--base-rate", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_synthesize)

    for name, command in sub.choices.items():
        add_missing_help(name, command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    return func(args)


if __name__ == "__main__":
    sys.exit(main())
