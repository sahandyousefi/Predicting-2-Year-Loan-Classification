# Changelog

All notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). A release is made by pushing a tag `vMAJOR.MINOR.PATCH`; the release workflow checks that the tag, `credit_risk.__version__` and a dated section below agree, runs the tests, builds the wheel and source distribution, and publishes this section as the release notes.

## [Unreleased]

### Added

- Leakage and integrity audit (`credit-risk leakage-audit`): single-feature AUC screen, post-outcome column names, exact and near-duplicate rows shared by the training and test samples, and label conflicts.
- Adversarial validation (`credit-risk adversarial`): a cross-validated domain classifier with a DeLong interval, permutation drivers of the shift, density-ratio weights for the development sample and their effective sample size.
- Schema validation of structured LLM outputs with salvage of wrapped objects, a bounded repair loop and repair statistics by task and provider (`credit-risk repair-stats`).
- Latency and throughput benchmark of the scoring API, the batch scorer and each scoring stage (`credit-risk benchmark`).
- Integrity checks for model bundles: a manifest with the file hash, package version, input schema fingerprint and features, verified on every load before unpickling (`credit-risk verify-bundle`).
- Monitoring job (`credit-risk monitor`) that grades input and score PSI, approval rate change, excess ECE, the observed to expected default ratio, Hosmer-Lemeshow and the AUC drop against amber and red limits in `configs/monitoring.yaml`, with a weekly GitHub Actions workflow.
- PD term structure from the discrete-time hazard model: cumulative, marginal and forward PD, 12-month and lifetime PD per account, flat hazard extrapolation beyond the fitted window and a Kaplan-Meier backtest (`credit-risk term-structure`).
- IFRS 9 style staging and expected credit loss (`credit-risk ecl`): discounted 12-month and lifetime ECL on amortizing balances, a significant increase in credit risk rule on lifetime PDs over the same remaining period at origination and at the reporting date, a 30 days past due backstop, threshold sensitivity, and a synthetic loan book with known deterioration.
- Two-stage LGD model (`credit-risk lgd`): cure probability by logistic regression and loss given no cure by fractional logit, compared with a one-stage fractional logit, and downturn LGD from the worst observed years, a model conditioned on the annual default rate and the Frye-Jacobs link, on simulated workouts with a systematic factor.
- Long-run average default rate with a margin of conservatism by EBA category (`credit-risk moc`): an autocorrelation-adjusted upper bound for general estimation error, recalibration of PDs to the best estimate and to the estimate plus margin with the change in IRB capital, and a rolling-window coverage study.
- Hybrid policy retrieval (`credit-risk retrieval-eval`): Okapi BM25, an offline dense retriever by latent semantic analysis, and reciprocal rank fusion of any set of retrievers, evaluated on lexical and paraphrased queries with paired bootstrap intervals for the MRR difference.
- Redaction of personal data from application text before the extraction prompt (`credit-risk pii-eval`): typed placeholders for names, addresses, email addresses, phone numbers, social security and account numbers, with entity-level recall and precision on synthetic applications with known spans, uncovered forms and decoys.
- Selective field extraction (`credit-risk selective-extract`): consensus across prompt versions with per-field agreement as confidence, coverage against selective accuracy, and an abstention threshold certified by a Clopper-Pearson lower bound on a calibration split.
- Read-only analyst assistant (`credit-risk assistant`): JSON tool calls restricted to an allowlist of score, explanation and policy lookup tools, argument schemas, a step limit, number grounding of answers, a hash-chained JSONL audit log, and 13 scripted evaluation tasks including four write attempts.
- Mutation-based evaluation of the injection screen (`credit-risk injection-mutations`): attacks transformed by paraphrase, character obfuscation, base64, delimiters and translation, benign statements by meaning-preserving operators, with detection by family and Wilson intervals.
- Local model registry (`credit-risk registry`): bundles keyed by content hash with staging, production and archived stages, a single production bundle, a transition history with reasons, and a load path that checks the file against the hash held in the index. The API serves the production bundle when `CREDIT_RISK_REGISTRY` is set, and `credit-risk monitor --registry` monitors a stage.
- Signed bundle manifests: HMAC-SHA256 over the canonical manifest with a key from `CREDIT_RISK_SIGNING_KEY`, verified on every load and registration, `CREDIT_RISK_REQUIRE_SIGNED=1` to refuse loading without a key, and `credit-risk sign-bundle` for key rotation.
- Comparison of Platt, isotonic and beta calibration with selection by cross-validated log loss and the effect of each map on approvals, bad rate and profit at the break-even cut-off (`credit-risk calibration-select`).
- Reproducibility check (`credit-risk reproduce`): repeated training from a fresh read of the data with the configured seed, compared on the data hash, held-out PDs, coefficients and decisions within an absolute tolerance, with the next seed reported for scale.
- Versioned API schema (1.1) with an `X-Schema-Version` header, a `/schema` endpoint, an optional `application_id` echoed in responses, stored contracts and example payloads per version, and a breaking-change check between versions (`credit-risk api-contract`).
- Sequential monitoring (`credit-risk sequential`): two-sided CUSUM and EWMA charts on the standardized mean log-odds of each batch and on observed against expected defaults, with run lengths simulated under population and calibration shifts.
- Power analysis of validation tests (`credit-risk power`): defaults needed to detect an AUC drop with the Hanley-McNeil variance, checked by simulation with DeLong errors, and obligors needed per grade for the exact binomial test, with the power of each grade at its observed size.
- Segmentation analysis (`credit-risk segmentation`): pooled, interaction and separate logistic models for thin-file and established borrowers, compared within each segment by paired DeLong tests and calibration, with events per parameter of each fit and a generator with known segment heterogeneity.
- Rating stability across refits (`credit-risk rating-stability`): rolling-window refits on synthetic vintages scored on a common out-of-time panel, with Kendall's tau between grade order and default rate, migration matrices between consecutive refits and the Shorrocks mobility index.
- Global surrogate trees for the boosted model (`credit-risk surrogate`): held-out fidelity by depth as the $R^2$ of log-odds, Spearman correlation, decision agreement with Cohen's kappa and surrogate AUC, and merged leaf rules sorted by PD.
- Model card drafting (`credit-risk draft-card`): performance, decision threshold and driver sections drafted from a run's `metrics.json` with prompt `model_card_section` v1, a sentence-level check of cited cells, numbers and directions of effect, removal of unverified sentences, template fallback per section, a provenance table and a labeled sentence set with known misses.
- Complaint routing (`credit-risk complaints`): synthetic complaints about credit decisions in six regulatory categories, prompt `complaint_classification` v1 with category and quote validation and review routing, a TF-IDF logistic baseline, macro-F1 with paired bootstrap intervals, and a phrasing-shift setting.
- Spanish adverse action notices (`credit-risk notice-es`): prompts `notice_translation` v1 and `notice_back_translation` v1, checks of codes, order, Spanish topic terms, numbers, untranslated text and Spanish prohibited-basis terms, reason preservation through a back-translation by a separate request, a fallback to reviewed Spanish reason texts, and 18 labeled drafts with two documented misses.
- Shadow scoring in the API: a challenger bundle from `CREDIT_RISK_SHADOW_MODEL` or a registry stage scored in a background task after each response, a JSON Lines log of request id, bundle ids, PDs and decisions without applicant attributes, `X-Request-ID` on every response, isolation of challenger failures, and a disagreement report (`credit-risk shadow-report`) with agreement, kappa, swap sets and PD differences.
- Structured JSON request logs: one line per request from an allowlist of fields (request id, method, route template, status, latency, schema version, applicant and decline counts, bundle id, exception type), no bodies, query strings or messages, and client request ids screened by the personal data detectors, with tests that check every line for personal data.
- Request size and rate limits in the API: 413 for bodies above `CREDIT_RISK_MAX_BODY_BYTES`, declared or streamed, and per-client token buckets (`CREDIT_RISK_RATE_LIMIT`, `CREDIT_RISK_RATE_BURST`) answering 429 with `Retry-After`, with `/health` exempt, rejections in the request log and tests for every rejection path.
- Noise robustness (`credit-risk noise-robustness`): keyboard typos, optical character confusions and truncation at a chosen rate, with extraction accuracy, wrongly accepted values and hallucination by rate, and the false rejection and detection rates of the notice validator on noisy drafts.
- Prompt regression suite (`credit-risk prompt-regression`, `make prompt-check`): a lock file of template fingerprints that rejects edits to released versions and duplicate new versions, snapshots of rendered messages and offline replies per version, and unified diffs of any change.
- Expected maximum profit (`credit-risk emp`): EMP of Verbraken et al. (2014) computed exactly on the ROC convex hull, the expected approval rate at the optimal cut-offs, a portfolio prior for samples with other class proportions, and EMP against AUC rankings with paired bootstrap intervals.
- Missing data study (`credit-risk missing-data`): MCAR, MAR and self-masking MNAR missingness at a target rate, imputation of raw inputs before feature engineering, and AUC, Brier score and ECE of median imputation, missing indicators, iterative imputation and native boosting handling against complete-data fits.
- Interaction strength (`credit-risk interactions`): Friedman's H-statistic and its unnormalized version for every pair of raw inputs of the boosted model, a parametric bootstrap reference under an additive model with Bonferroni-corrected flags, and a planted utilization by age interaction in the synthetic generator (`SyntheticSpec.interaction`).
- Attribution of a change in mean PD between two samples to input groups by Shapley values (`credit-risk pd-attribution`), exactly additive, exact on small samples and on shared random row pairs above a limit, for a bundle file or a registry stage.
- Operational runbook (`docs/runbook.md`) for deployment, rollback, key rotation and incident response, run block by block on synthetic data by `tests/test_runbook.py`, with registry rollback to the previous production bundle, `registry verify` and `registry resign` for key rotation, and `credit-risk generate-key`.
- Label noise study (`credit-risk label-noise`): symmetric, missed-default and feature-dependent flips of the training labels, their effect on AUC, calibration and standardized coefficients on clean test labels, the class-conditional correction of PDs with known flip rates, and confident learning flags and self-confidence ranking of suspect labels from out-of-fold predictions, scored against the known flips.

### Changed

- The injection screen also matches its patterns on a de-obfuscated view of the text (look-alike letters, leetspeak, spaced letters, base64 payloads) and recognizes `<|im_start|>`, `### SYSTEM:` and `[[system]]` delimiters. `screen_user_text(normalize=False)` restores the previous behaviour.
- `extract_fields` redacts personal data before building the prompt and checks quotes against the redacted text; pass `redact_pii=False` to send the screened text unchanged.
- `load_bundle` refuses a bundle without a manifest unless called with `verify=False`. Bundles saved by earlier versions must be saved again or loaded explicitly as trusted.
- Batch scoring of 10,000 rows is about 20 times faster: reason codes are selected for all rows with one stable sort instead of a per-row loop. Equal contributions are now ordered by reason code.

### Fixed

- Logistic models work with scikit-learn 1.10, which removed `penalty`, replaced `C` by `alpha = 1 / C` and deprecated the liblinear solver; `models.linear.logistic_regression` maps one parameterization to the installed version.
- CI installs the `serve` extra, and the registry and API contract tests no longer fail at import when FastAPI or pydantic is missing. Type errors in the complaint metrics and the shadow scorer are fixed, so the mypy step passes again.
- `credit-risk synthesize` creates the parent directory of the output file instead of failing when it does not exist.
- The reweighing property test no longer fails the Hypothesis filter health check on some seeds; it now builds samples with every group and outcome cell populated instead of rejecting draws.
- The request log privacy test no longer fails intermittently when a timestamp or latency happens to contain the digits of an applicant input; generated fields are checked for format and excluded from the substring check.

## [0.1.0] - 2026-02-14

First tagged release of the package that replaces the original exploration notebook.

### Added

- Data: typed YAML configuration, schema validation, a loader for the Kaggle Credit Risk Benchmark Dataset and a synthetic generator with the same schema, used by all tests and CI.
- Features: engineered ratios, Weight of Evidence binning with Information Value, and optional text embeddings of loan-purpose descriptions with an ablation study.
- Models: penalized logistic regression, a points-scaled scorecard, histogram gradient boosting, XGBoost and LightGBM with monotonic constraints, a PyTorch MLP, a stacked ensemble, Optuna tuning with nested cross-validation, a discrete-time survival model and reject inference.
- Validation: KS, Gini, lift and gain tables, calibration with reliability curves, DeLong tests, bootstrap intervals, out-of-time validation, conformal and Venn-Abers intervals, prior-shift recalibration and champion-challenger comparison.
- Portfolio: PD master scale with grade-level calibration tests, Basel IRB capital, Vasicek loss simulation with VaR and expected shortfall, stress scenarios, point-in-time and through-the-cycle calibration and cut-off sensitivity.
- Explainability and fairness: SHAP, reason codes and their stability, PDP and ICE curves, counterfactual recourse, age-band fairness analysis and mitigation with its profit cost.
- Monitoring and serving: PSI and CSI drift, run tracking, batch scoring, a FastAPI service, a Streamlit app, a static HTML validation report and a Docker Compose stack.
- LLM applications: a provider-agnostic client with an offline mock, versioned prompts, grounded adverse action notices with an adversarial evaluation set, policy retrieval and question answering with claim-level faithfulness, quote-grounded field extraction with bureau consistency checks, injection guardrails, a response cache and per-task budgets.
- Engineering: ruff, mypy and Hypothesis property tests in CI on Python 3.10 and 3.12, and a tag-driven release workflow.

[Unreleased]: https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification/releases/tag/v0.1.0
