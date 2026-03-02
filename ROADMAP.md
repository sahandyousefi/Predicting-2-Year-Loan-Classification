# Roadmap

This file tracks the development plan for the credit risk project. The notebook remains the record of the original exploration; the package under `src/credit_risk` is the production version of that work. Items are numbered `<phase>.<item>` and move to the Completed section when they land.

## Target layout

```
.
├── app/streamlit_app.py          single-applicant scoring app
├── configs/default.yaml          model, split and cost parameters
├── configs/llm_budgets.yaml      budgets per LLM task
├── configs/monitoring.yaml       alert limits of the monitoring job
├── configs/model_inventory.yaml  static fields of the model inventory record
├── data/README.md                dataset source and download steps
├── docs/                         results, methodology, components, LLM design,
│                                 serving, commands, model card, runbook, development
├── notebooks/                    exploration and validation figure notebooks
├── src/credit_risk/
│   ├── config.py                 typed configuration
│   ├── cli.py                    command line entry points
│   ├── data/                     schema, validation, loading, synthetic data
│   ├── features/                 engineered features, WoE binning
│   ├── models/                   pipelines, scorecard, registry, tuning
│   ├── evaluation/               metrics, calibration, DeLong, thresholds
│   ├── explain/                  SHAP, reason codes, PDP/ICE, fairness
│   ├── monitoring/               drift, experiment tracking
│   ├── portfolio/                rating scale, capital, stress testing, pricing
│   ├── serving/                  FastAPI service, batch scoring
│   ├── reporting/                validation figures and reports
│   ├── validation/               leakage, sample shift, collinearity, checklist
│   └── llm/                      LLM client, prompts, retrieval, notices
├── constraints/                  tested dependency versions
├── scripts/                      release, dependency, documentation, mutation and latency checks
├── tests/
├── .github/workflows/          CI and release workflows
├── CHANGELOG.md
├── pyproject.toml
├── docker-compose.yml
├── Makefile
└── Dockerfile
```

## Phase 1: Foundations


## Phase 2: Modeling


## Phase 3: Explainability and fairness


## Phase 4: Monitoring and MLOps


## Phase 5: Serving


## Phase 6: LLM applications


## Phase 7: Documentation


## Phase 8: Validation and robustness


## Phase 9: Advanced modeling


## Phase 10: LLM applications II


## Phase 11: Reporting


## Phase 12: Portfolio risk and regulatory use


## Phase 13: Explainability and fairness II


## Phase 14: LLM applications III


## Phase 15: Engineering quality


## Phase 16: Model risk management


## Phase 17: LLM applications IV


## Phase 18: Operations


## Phase 19: Expected credit loss and risk parameters


## Phase 20: LLM applications V


## Phase 21: Engineering II


## Phase 22: Validation and monitoring III


## Phase 23: LLM applications VI


## Phase 24: Operations II


## Phase 25: Validation and modeling IV


## Phase 26: LLM applications VII


## Phase 27: Engineering III


## Phase 28: Validation and modeling V


## Phase 29: LLM applications VIII


## Phase 30: Engineering IV


## Phase 31: Documentation II


## Phase 32: Validation and modeling VI


## Phase 33: LLM applications IX


## Phase 34: Engineering V


## Phase 35: Validation and modeling VII


## Phase 36: LLM applications X


## Phase 37: Engineering VI

- [ ] 37.1 Split of the command line module into one module per topic, with unchanged commands and a test of import time
- [ ] 37.2 Software bill of materials and a check of the pinned dependencies for known vulnerabilities in the weekly job

## Completed

- [x] 2026-02-02: 1.1 Package layout under src/credit_risk with pyproject.toml and optional extras
- [x] 2026-02-02: 1.2 Replace the deprecated logistic regression penalty argument
- [x] 2026-02-02: 1.3 YAML configuration with typed dataclasses
- [x] 2026-02-02: 1.4 Data schema and validation checks
- [x] 2026-02-02: 1.5 Synthetic data generator matching the benchmark schema
- [x] 2026-02-02: 1.6 Dataset loader with validation and data/README.md
- [x] 2026-02-03: 1.7 Ruff and pre-commit configuration
- [x] 2026-02-03: 1.8 GitHub Actions CI on Python 3.10 and 3.12
- [x] 2026-02-03: 1.9 Makefile for common tasks
- [x] 2026-02-03: 1.10 MIT license
- [x] 2026-02-03: 1.11 Move the exploration notebook to notebooks/
- [x] 2026-02-03: 1.12 Command line interface
- [x] 2026-02-03: 2.1 Weight of Evidence binning and Information Value
- [x] 2026-02-04: 2.2 Logistic scorecard with points-to-double-odds scaling
- [x] 2026-02-04: 2.3 Credit metrics: KS, Gini, lift and gain tables
- [x] 2026-02-04: 2.4 Probability calibration with Brier score and reliability curves
- [x] 2026-02-04: 2.5 DeLong test for paired ROC-AUC comparison
- [x] 2026-02-04: 2.6 Expected loss threshold selection (PD x LGD x EAD)
- [x] 2026-02-05: 2.7 Model registry with XGBoost and LightGBM as optional extras
- [x] 2026-02-05: 2.8 Optuna tuning with nested cross-validation
- [x] 2026-02-05: 2.9 Model comparison report
- [x] 2026-02-05: 3.1 SHAP global and local explanations
- [x] 2026-02-05: 3.2 Adverse action reason codes from local attributions
- [x] 2026-02-05: 3.3 Partial dependence and ICE curves
- [x] 2026-02-05: 3.4 Age-band fairness analysis
- [x] 2026-02-05: 3.5 Model card
- [x] 2026-02-06: 4.1 PSI and CSI drift monitoring
- [x] 2026-02-06: 4.2 Batch scoring command
- [x] 2026-02-06: 4.3 Experiment tracking with MLflow and run fingerprints
- [x] 2026-02-06: 5.1 FastAPI scoring service
- [x] 2026-02-06: 5.2 Dockerfile
- [x] 2026-02-07: 6.1 Provider-agnostic LLM client with a deterministic mock provider
- [x] 2026-02-07: 6.2 Versioned prompt templates
- [x] 2026-02-07: 6.3 Grounded adverse action notice generation
- [x] 2026-02-07: 6.4 Credit policy corpus and retrieval with recall@k and MRR
- [x] 2026-02-07: 6.5 Underwriter summary from score, reason codes and policy
- [x] 2026-02-07: 6.6 LLM evaluation harness and prompt injection guardrails
- [x] 2026-02-07: 7.3 README rewrite for the package
- [x] 2026-02-08: 4.4 Champion-challenger evaluation
- [x] 2026-02-08: 6.7a Synthetic loan-purpose descriptions and a text embedding module
- [x] 2026-02-08: 6.7b Ablation study of text embedding features
- [x] 2026-02-08: 7.1 docs/methodology.md
- [x] 2026-02-08: 7.2 docs/llm_design.md with an architecture diagram
- [x] 2026-02-08: 8.1 Synthetic vintage column and out-of-time validation
- [x] 2026-02-09: 8.2 Monotonic constraints in gradient boosting models
- [x] 2026-02-09: 8.3 Bootstrap confidence intervals for every reported metric
- [x] 2026-02-09: 8.4 Conformal prediction and Venn-Abers intervals for PD
- [x] 2026-02-09: 8.5 Prior-shift recalibration of PD to a target portfolio default rate
- [x] 2026-02-09: 8.6 Reject inference on a synthetic through-the-door population
- [x] 2026-02-10: 9.1 Discrete-time survival model for time to default
- [x] 2026-02-10: 9.2 Tabular neural network baseline in PyTorch as an optional extra
- [x] 2026-02-10: 9.3 Stacked ensemble with out-of-fold predictions
- [x] 2026-02-10: 10.1a Extraction schema, quote-grounded validation and rule-based baseline
- [x] 2026-02-10: 10.1b Synthetic application texts and field-level extraction evaluation
- [x] 2026-02-10: 10.2 Consistency checks between extracted fields and bureau attributes
- [x] 2026-02-10: 10.3 Prompt version comparison report on the evaluation sets
- [x] 2026-02-11: 11.1a Figure module for discrimination, calibration, gain, profit and vintage plots
- [x] 2026-02-11: 11.1b Notebooks that reproduce the key figures on synthetic data
- [x] 2026-02-11: 11.2 Static HTML validation report generated from a run
- [x] 2026-02-11: 11.3 Streamlit app for single-applicant scoring and explanation
- [x] 2026-02-12: 12.1 PD master scale with rating grades, monotonic default rates and grade-level binomial and Jeffreys calibration tests
- [x] 2026-02-12: 12.2 Basel IRB risk weights and capital requirement from PD and LGD under the asymptotic single risk factor model
- [x] 2026-02-12: 12.3 Portfolio loss distribution by Monte Carlo under the Vasicek one-factor model, with expected loss, VaR and expected shortfall
- [x] 2026-02-12: 12.4 Macroeconomic stress scenarios through a systematic factor shift, with stressed PDs and capital
- [x] 2026-02-12: 12.5 Point-in-time and through-the-cycle PD calibration on synthetic vintages with a cyclical default rate
- [x] 2026-02-12: 12.6 Sensitivity of the cut-off, approval rate and profit to LGD, EAD and margin assumptions
- [x] 2026-02-12: 13.1 Counterfactual explanations with immutable inputs and monotone directions (actionable recourse)
- [x] 2026-02-13: 13.2 Stability of reason codes under small input perturbations and across model refits
- [x] 2026-02-13: 13.3 Fairness mitigation by group-aware thresholds and reweighing, with the profit cost of each constraint
- [x] 2026-02-13: 14.1 Policy question answering with claim-level faithfulness scoring against retrieved sections
- [x] 2026-02-13: 14.2 Adversarial evaluation set for notices: prohibited-basis leakage, reason reordering and invented reasons
- [x] 2026-02-13: 14.3 Response cache keyed by prompt fingerprint, with cost and latency budgets per task
- [x] 2026-02-13: 15.1 Property-based tests with Hypothesis for metrics, binning and attribution invariants
- [x] 2026-02-13: 15.2 Static type checking with mypy in CI
- [x] 2026-02-14: 15.3 Docker Compose with the scoring API and the Streamlit app
- [x] 2026-02-14: 15.4 Release workflow: version tags, changelog and wheel build
- [x] 2026-02-14: 16.1 Leakage and integrity audit: single-feature AUC screen, exact and near-duplicate rows shared by the training and test samples, and post-outcome columns
- [x] 2026-02-14: 16.2 Adversarial validation between development and scoring samples, with the features that drive the separation and importance weights for the shift
- [x] 2026-02-15: 16.3 Multicollinearity diagnostics: variance inflation factors, correlation clusters and coefficient sign checks against the expected direction of risk
- [x] 2026-02-15: 16.4 Spline-based generalized additive model as an interpretable benchmark, with shape functions and a comparison against the scorecard and gradient boosting
- [x] 2026-02-15: 16.5 Validation checklist generated from a run, organized by conceptual soundness, outcomes analysis and ongoing monitoring, with each item linked to its evidence
- [x] 2026-02-15: 17.1 LLM judge for notice quality, with agreement against a labeled set (Cohen's kappa), position-bias and self-preference checks
- [x] 2026-02-15: 17.2 Monitoring commentary drafted from drift and performance tables, with every number in the text checked against its source table
- [x] 2026-02-16: 17.3 JSON schema validation with a bounded repair loop for structured outputs, and repair statistics per task and provider
- [x] 2026-02-16: 18.1 Latency and throughput benchmark of the scoring API and the batch scorer
- [x] 2026-02-16: 18.2 Integrity checks for model bundles: content hashes, input schema version and package version on load
- [x] 2026-02-16: 18.3 Scheduled monitoring job combining drift, calibration and alert thresholds in one report
- [x] 2026-02-17: 19.1 Lifetime PD term structure from the discrete-time survival model, with 12-month and lifetime PD per applicant
- [x] 2026-02-17: 19.2 IFRS 9 style staging with a significant increase in credit risk rule on synthetic origination and reporting PDs, and 12-month against lifetime expected credit loss
- [x] 2026-02-17: 19.3 Two-stage LGD model on synthetic recoveries: cure probability and loss given no cure, with downturn LGD under the systematic factor
- [x] 2026-02-17: 19.4 Long-run average default rate and a margin of conservatism for the PD calibration, with the effect on IRB capital
- [x] 2026-02-17: 19.5 Comparison of Platt, isotonic and beta calibration with cross-validated selection and the effect on the cut-off
- [x] 2026-02-18: 20.1 Hybrid policy retrieval: BM25 and dense scores combined by reciprocal rank fusion, evaluated with recall@k and MRR against the current retriever
- [x] 2026-02-18: 20.2 PII redaction of applicant text before any prompt, with recall and precision on synthetic applications containing names, addresses and account numbers
- [x] 2026-02-18: 20.3 Selective extraction: per-field confidence from agreement across prompt versions, coverage against accuracy curves and an abstention threshold
- [x] 2026-02-18: 20.4 Read-only analyst assistant with an allowlist of tools (score, explain, policy lookup), an audit log of every call and scripted evaluation tasks
- [x] 2026-02-18: 20.5 Mutation-based injection set (paraphrase, encoding, delimiter and language changes) to measure guardrail detection beyond the fixed examples
- [x] 2026-02-18: 21.1 Local model registry with stages (staging, production, archived) keyed by bundle hash, used by the API and the monitoring job
- [x] 2026-02-18: 21.2 Signed bundle manifests with an HMAC key from the environment, closing the replacement gap of hash-only checks
- [x] 2026-02-19: 21.3 Reproducibility check: retraining on the same data, configuration and seed gives the same predictions and coefficients within tolerance
- [x] 2026-02-19: 21.4 Versioned API request schema with backward-compatibility tests against stored example payloads
- [x] 2026-02-19: 22.1 Sequential monitoring of the score distribution and the default rate with CUSUM and EWMA charts, with the average run length to an alarm under simulated drift and the false alarm rate on stable data
- [x] 2026-02-19: 22.2 Power analysis for validation tests: the number of defaults needed to detect a given AUC drop with the DeLong test and a given PD miscalibration with the binomial test by grade
- [x] 2026-02-20: 22.3 Segmentation analysis: separate models for thin-file and established borrowers against a pooled model with interaction terms, judged by paired AUC differences and calibration within each segment
- [x] 2026-02-20: 22.4 Rating stability across synthetic vintages: rank order of grade default rates (Kendall tau) and migration matrices between consecutive refits
- [x] 2026-02-20: 22.5 Global surrogate tree for the gradient boosting model, with fidelity on held-out data as a function of depth
- [x] 2026-02-20: 23.1 Model documentation drafting: model card sections drafted from run artifacts, with every number checked against its source and unverifiable sentences removed
- [x] 2026-02-20: 23.2 Prompt regression suite: stored mock outputs per prompt version, a template fingerprint check that requires a version bump on any change, and a diff report
- [x] 2026-02-21: 23.3 Classification of synthetic customer complaints about credit decisions into regulatory categories, LLM against a TF-IDF logistic baseline, with macro-F1 and bootstrap intervals
- [x] 2026-02-21: 23.4 Spanish adverse action notices with back-translation and a check that every reason of the English source is preserved
- [x] 2026-02-21: 23.5 Robustness of extraction and notices to input noise (typos, OCR-style character errors, truncation), with accuracy as a function of the noise rate
- [x] 2026-02-21: 24.1 Shadow scoring of a challenger bundle inside the API, logged next to the champion decision and never returned, with a disagreement report
- [x] 2026-02-21: 24.2 Structured JSON request logs with request ids and no personal data, checked by tests against the PII patterns
- [x] 2026-02-21: 24.3 Request size and rate limits in the API, with tests for the rejection paths
- [x] 2026-02-22: 24.4 Operational runbook in docs/runbook.md covering deployment, rollback to the previous production bundle, key rotation and incident response, with every command exercised in tests
- [x] 2026-02-22: 25.1 Expected maximum profit (EMP) for model selection, with the loss fraction integrated over its distribution, the profit-optimal approval rate, and a comparison against the AUC ranking of the registry models with bootstrap intervals
- [x] 2026-02-22: 25.2 Missing data study: MCAR, MAR and MNAR missingness injected into synthetic data, and the effect of median imputation, missing indicators, iterative imputation and native gradient boosting handling on AUC and calibration
- [x] 2026-02-22: 25.3 Friedman's H-statistic for pairwise interaction strength in the gradient boosting model, with a reference distribution from refits under an additive model and a check on data with a planted interaction
- [x] 2026-02-22: 25.4 Attribution of a change in mean PD between two samples to individual inputs by Shapley values over feature groups, with exact additivity, for monitoring reports
- [x] 2026-02-23: 25.5 Label noise: sensitivity of AUC, calibration and coefficients to random and feature-dependent label flips, and detection of suspect labels from out-of-fold predictions
- [x] 2026-02-23: 26.1 Follow-up questions after a decline answered from the reason codes and counterfactual recourse only, with refusal of prohibited-basis and out-of-scope questions, evaluated on a scripted question set
- [x] 2026-02-23: 26.2 Summaries of credit policy changes between two versions, with every claimed change checked against a structural diff of the sections
- [x] 2026-02-23: 26.3 Verbalized confidence of field extraction against agreement-based confidence: reliability curves and expected calibration error on synthetic applications
- [x] 2026-02-24: 26.4 Cascade between a small and a large provider with a confidence gate, evaluated as an accuracy against cost frontier under the task budgets
- [x] 2026-02-24: 27.1 Data lineage in bundle manifests: content hash of the training data, the configuration and the source revision, reported by verify-bundle and the registry
- [x] 2026-02-24: 27.2 ONNX export of the logistic and gradient boosting pipelines as an optional extra, with prediction parity tests
- [x] 2026-02-24: 27.3 Model inventory record with risk tier, owner, intended use and validation dates, generated from a run and validated against a JSON schema
- [x] 2026-02-25: 28.1 Predictive multiplicity: a Rashomon set of models within an AUC tolerance of the best fit, with ambiguity and discrepancy of approve and decline decisions at the cut-off and the range of PD each applicant receives across the set
- [x] 2026-02-25: 28.2 Stability of feature selection across bootstrap samples for L1 logistic regression and the Information Value screen, measured by the Nogueira stability index with confidence intervals
- [x] 2026-02-25: 28.3 Learning curves: AUC, Brier score and calibration slope against training sample size with bands over repeated subsamples, and an inverse power law fit to estimate the gain from more data
- [x] 2026-02-25: 28.4 Time-ordered cross-validation over synthetic vintages (expanding window) against random folds, comparing the hyperparameters selected and the optimism of the cross-validated AUC against a later vintage
- [x] 2026-02-25: 28.5 Cost-sensitive training against post-hoc thresholding: class weights and example-dependent costs from exposure against an unweighted model with a cost-optimal cut-off, compared on realized profit and calibration
- [x] 2026-02-26: 29.1 Chunking study for policy retrieval: whole sections, fixed word windows with overlap and sentence windows, compared on recall@k, MRR and context length per query
- [x] 2026-02-26: 29.2 Self-consistency check for notices: agreement of the cited reasons across sampled generations as a flag for unsupported content, with detection rates on the adversarial set
- [x] 2026-02-26: 29.3 Demonstration selection for extraction prompts: zero-shot, random and nearest-neighbour few-shot examples, compared on field accuracy and prompt length
- [x] 2026-02-26: 29.4 Retrieval against full-context prompting for policy questions, compared on claim-level faithfulness, answer accuracy and prompt tokens
- [x] 2026-02-26: 30.1 Smoke test that runs every command line entry point on a small synthetic sample, with a coverage report and a minimum coverage threshold in CI
- [x] 2026-02-26: 30.2 JSON schemas for the files under configs/, checked in tests and on load with messages that name the offending key
- [x] 2026-02-27: 30.3 Constraints file of the tested dependency versions and a weekly CI job against the newest releases
- [x] 2026-02-27: 31.1 README reduced to the problem, design, main findings and usage, with the detailed study results moved to docs/results.md grouped by topic
- [x] 2026-02-27: 31.2 Command reference generated from the argument parser, and tests that every relative link, anchor and `credit-risk` command in the documentation resolves
- [x] 2026-02-27: 32.1 H-measure with the cost distribution derived from the LGD and margin assumptions, compared with AUC and expected maximum profit on models whose ROC curves cross
- [x] 2026-02-27: 32.2 Upper confidence bounds for the PDs of low-default grades (Pluto and Tasche), with independent and correlated defaults, and their effect on IRB capital
- [x] 2026-02-28: 32.3 Off-policy evaluation of a new cut-off from logged decisions with a random approval share: inverse propensity, self-normalized and doubly robust estimates against the known profit of synthetic applicants
- [x] 2026-02-28: 32.4 Subgroup calibration audit over intersections of inputs, with multicalibration post-processing and its effect on discrimination and approvals
- [x] 2026-02-28: 33.1 Prediction-powered inference for notice and answer quality: LLM judge scores on many outputs corrected by a small reviewed sample, with coverage and interval width against the reviewed sample alone
- [x] 2026-02-28: 33.2 Paired tests for prompt version changes: exact McNemar test, sequential stopping and the number of cases needed to detect a given change in accuracy
- [x] 2026-02-28: 33.3 Indirect prompt injection through retrieved policy sections and complaint text, with detection and containment rates for the assistant and the question answering path
- [x] 2026-02-28: 33.4 Conformal risk control for claim filtering in policy answers: a bound on the expected share of unsupported claims that reach the reader
- [x] 2026-03-01: 34.1 Mutation testing of the metric, capital and reason code modules, with surviving mutants reviewed and covered by new tests
- [x] 2026-03-01: 34.2 Latency budget of the scoring path checked in CI against a stored baseline with a tolerance for runner noise
- [x] 2026-03-01: 35.1 Default and prepayment as competing risks: cause-specific discrete-time hazards, cumulative incidence against the PD that treats prepaid loans as censored, and the effect on lifetime expected loss
- [x] 2026-03-01: 35.2 Performance estimates before outcomes mature: expected AUC, default rate and profit of unlabeled applicants from calibrated PDs, under covariate shift and under a change in the relation between inputs and default
- [x] 2026-03-02: 35.3 Proxy discrimination without the protected attribute: bias of disparity estimates based on predicted group membership, and bounds that hold for any relation consistent with the data
- [x] 2026-03-02: 35.4 Risk-based pricing with acceptance that depends on the offered rate: profit-optimal rates, adverse selection among accepted offers and the approval rate against a single price
- [x] 2026-03-02: 36.1 Counterfactual fairness of the text pipeline: names, family status and other protected details swapped in application texts, with the change in extracted fields, complaint routes and notices
- [x] 2026-03-02: 36.2 Readability of adverse action notices: grade-level formulas and sentence checks as a constraint next to the grounding checks, for English and Spanish
- [x] 2026-03-02: 36.3 Categories of bank transaction descriptions for an affordability check, LLM against a TF-IDF baseline, with the error carried through to estimated disposable income
- [x] 2026-03-02: 36.4 Canary set for provider changes: fixed prompts replayed on a schedule, with a sequential test for a change in accuracy or format after a silent model update
