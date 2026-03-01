# Development

## Tests and CI

```bash
make lint
make typecheck
make test
make coverage
```

Tests run on synthetic data only and cover validation, features, every model family, metrics against reference implementations (for example KS against `scipy.stats.ks_2samp` and the DeLong AUC against scikit-learn), additivity of attributions, the API, and the LLM checks with mock providers. `tests/test_properties.py` uses Hypothesis to check invariants on generated inputs rather than fixed examples: KS and Gini stay in range and are unchanged by increasing transforms of the score, gain tables account for every row, WoE bins are ordered with monotonic event rates and non-negative IV contributions, linear attributions add up to the log-odds for any input, reason codes are positive, ordered and capped, PSI is zero for identical samples, the prior shift preserves rank order and inverts exactly, IRB capital is non-negative and linear in LGD, and reweighing makes group and outcome independent whenever every cell is populated. The reason code property found that a contribution below the reporting precision could be listed as a reason with a value of zero; eligibility is now decided on the reported value. Every file under `configs/` has a JSON Schema in `validation/schemas/` and is checked against it when it is loaded, before any value is used; each violation names the dotted path of its key (`cost.lgd: 1.5 above 1`, or `cost.lgdd: unknown key; did you mean 'lgd'?`), and a test checks the committed files against their schemas. `tests/test_cli_smoke.py` runs every `credit-risk` command once on a small synthetic sample and a bundle trained in the test, and fails when a command is added without a case, so no entry point can break unnoticed. GitHub Actions runs lint and tests on Python 3.10 and 3.12, measures line coverage of the package and fails below 90%, and mypy with `check_untyped_defs` over the whole package on Python 3.12. Bringing the package to a clean type check fixed, among smaller annotation issues, a retry wrapper whose signature did not match the client protocol it wraps. Tests that need optional extras are skipped when the extra is not installed.

### Mutation testing

Line coverage shows that a formula was executed, not that a test would notice if it were wrong. `scripts/mutation.py` (`make mutation`) measures the second property for the modules in which an error is costly and easy to overlook: the credit metrics, the IRB capital formulas and the reason codes of adverse action notices. It changes one comparison, arithmetic operator, constant, default value or mapping entry at a time, and runs the unit tests of the module on each changed version (DeMillo et al., 1978). A change that no test fails on is a missing test, unless it cannot affect any result.

| Module | Mutants killed before review | Mutants killed after review | Left, with no effect on results |
| --- | --- | --- | --- |
| `evaluation/metrics.py` | 12 of 22 | 21 of 22 | 1 |
| `portfolio/capital.py` | 63 of 80 | 74 of 76 | 2 |
| `explain/reason_codes.py` | 10 of 31 | 31 of 31 | 0 |

Before the review the unit tests executed 107 of the 109 statements of these modules, and 48 of the 133 changed versions still passed. The gaps were material. The asset correlation of retail exposures could change by 10% without failing a unit test, because only the corporate risk weight was compared with a published value; the tests now use the illustrative risk weights of BCBS (2006) for all four asset classes. The mapping from model features to reason codes was checked for completeness only, so a notice could have cited income for a high debt ratio. The review also found a branch of the capital function that repeated what the formula already gives for defaulted exposures, which is removed.

Survivors without effect are listed with a reason in `scripts/mutation_reviewed.yaml`, and the script fails on a new survivor and on an entry that no longer applies. A run takes about half a minute and is scheduled weekly. Its limits: strings other than mapping values are not changed, each mutant holds a single change, and property-based tests are left out because their random inputs would make the status of a mutant vary between runs.

### Latency budget

`scripts/latency.py check` (`make latency`) runs in CI and fails when scoring becomes much slower. It times `score_frame` on 1, 1,000 and 10,000 rows and requests to `/score` and `/score/batch`, and compares them with `scripts/latency_baseline.json`. Raw milliseconds cannot serve as a budget on shared runners, so the check relies on three choices:

- Every time is divided by that of a fixed reference workload of interpreter, NumPy and pandas operations measured in the same run, which cancels most of the difference in speed between machines.
- The shortest of 30 calls is used. Other processes can only lengthen a call, so the minimum is the figure they disturb least. Calls of all paths and of the reference alternate.
- A path fails at 1.75 times its baseline, and only if it stays above this limit in three attempts.

The tolerance was set from repeated measurements on a container with two virtual CPUs. The table gives the range of the ratio to the baseline over 30 runs and all paths.

| Condition | Lowest ratio | Highest ratio | Runs over budget |
| --- | --- | --- | --- |
| Idle | 0.88 | 1.07 | 0 of 30 |
| One busy process per CPU | 0.85 | 1.15 | 0 of 30 |
| Two busy processes per CPU | 0.88 | 2.45 | 30 of 30 |

The check is therefore reliable on a runner with its own CPUs and not on an overcommitted one. It finds changes of order and misses small ones. Selecting reason codes in a per-row pandas loop, as an earlier version did, raises the ratio to 11 for 1,000 rows and to 26 for 10,000. Computing the attributions twice adds at most 13% and passes. `credit-risk benchmark` is the tool for differences of that size. A path that becomes faster by the same factor is reported, so that `python scripts/latency.py write` can store the improvement before a later change uses it up.

### Dependencies

`pyproject.toml` declares version ranges; `constraints/python3.10.txt` and `constraints/python3.12.txt` pin the versions the suite is tested with, including transitive dependencies. CI, the release workflow and the weekly monitoring job install against these pins, so a failed build points to a change in this repository. `.github/workflows/dependencies.yml` installs the newest releases allowed by the ranges once a week without the pins, lists the versions that differ and runs the tests, which separates upstream breakage from local changes. `scripts/constraints.py check` fails when a tested dependency has no pin or a pin outside its declared range, and `make constraints` resolves the pins again. PyTorch, MLflow and the LLM provider packages are not pinned because CI does not run them. Resolving the pins exposed one incompatibility: the last SHAP release for Python 3.10 cannot read models of XGBoost 3.1 and later, so the `gbm` extra caps XGBoost there.

## Documentation

`docs/cli_reference.md` is generated from the argument parser by `make docs`, and a test fails when it is out of date or when an argument has no description. `scripts/docs.py check` reads the README and every file under `docs/` and reports relative links and heading anchors that do not resolve, commands in shell blocks that the parser rejects, inline `credit-risk` commands with an unknown name or option, unknown `make` targets and references to files that are not in the repository. It checks that references resolve, not that the surrounding text is right; the numbers in `docs/results.md` are reproduced by the commands given there.

## Releases

The package version is defined once, in `credit_risk.__version__`, and `pyproject.toml` reads it from there. Changes are recorded in `CHANGELOG.md` under `Unreleased` and moved to a dated version section when a release is cut. Pushing a tag `vMAJOR.MINOR.PATCH` starts `.github/workflows/release.yml`, which stops unless the tag, the package version and a dated, non-empty changelog section agree (`scripts/release.py check`), runs the test suite, builds the wheel and source distribution, validates their metadata with `twine check`, and publishes a GitHub release with the distributions attached and the changelog section as its notes. `make dist` builds and checks the same distributions locally.

## References

- Basel Committee on Banking Supervision (2006). *International Convergence of Capital Measurement and Capital Standards: A Revised Framework*. Bank for International Settlements.
- DeMillo, R. A., Lipton, R. J., and Sayward, F. G. (1978). Hints on test data selection: Help for the practicing programmer. *Computer*, 11(4), 34-41.
