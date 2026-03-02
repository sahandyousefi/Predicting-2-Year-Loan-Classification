# Command Reference

Every `credit-risk` command with its arguments and defaults. This file is generated from the argument parser by `python scripts/docs.py write`; examples by topic are in [commands.md](commands.md).

## adversarial

Domain classifier test of sample shift.

| Argument | Default | Description |
| --- | --- | --- |
| `reference` | required | CSV of the reference sample |
| `current` | required | CSV of the current sample |
| `--folds` | `5` | cross-validation folds |
| `--min-auc` | `0.55` | AUC from which a shift is material |
| `--seed` | `0` | random seed |
| `--output` |  | write the Markdown report |
| `--weights-output` |  | importance weights per reference row |
| `--fail-on-shift` | flag | exit with status 1 on a material shift |

## affordability

Disposable income from bank transaction categories.

| Argument | Default | Description |
| --- | --- | --- |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--n-train` | `200` | statements for training |
| `--n-test` | `500` | statements for testing |
| `--opaque-rate` | `0.1` | share of descriptions that do not show the category |
| `--min-proba` | `0.6` | probability below which the baseline answers unknown |
| `--installment` | `0.15` | installment, share of income |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## api-contract

Check API schema compatibility.

| Argument | Default | Description |
| --- | --- | --- |
| `--write` | flag | store the current contract |

## assistant

Read-only analyst assistant and its tasks.

| Argument | Default | Description |
| --- | --- | --- |
| `--question` |  | answer one question |
| `--provider` | `rules` | 'rules' for the planner |
| `--model` |  | model bundle; default demo |
| `--n-cases` | `50` | synthetic applicants the assistant can look up |
| `--audit-log` |  | JSONL file, appended |
| `--seed` | `0` | random seed |

## benchmark

Latency and throughput of scoring.

| Argument | Default | Description |
| --- | --- | --- |
| `--model` |  | bundle; a synthetic demo if absent |
| `--url` |  | running API instead of in process |
| `--requests` | `200` | requests per endpoint |
| `--concurrency` | `1` | only with --url |
| `--batch-sizes` | `10 100` | applicants per request |
| `--rows` | `100 1000 10000` | rows per batch-scoring run |
| `--repeats` | `5` | repetitions with new random draws |
| `--output-dir` |  | directory for the output files |

## calibration-select

Platt, isotonic and beta calibration, selection and cut-off effect.

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `logistic` | model from the registry |
| `--n` | `12000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--lgd` | `0.45` | loss given default |
| `--margin` | `0.08` | margin earned on a good loan, share of exposure |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## canary

Detection of a silent provider change.

| Argument | Default | Description |
| --- | --- | --- |
| `action` | `study` | run the study, record a provider or send the set once; one of `study`, `reference`, `replay` |
| `--log` | `artifacts/canary.json` | reference and log |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--n` | `80` | prompts of the set |
| `--runs` | `10` | reference runs |
| `--run-length` | `365` | smallest mean number of replays between false alarms |
| `--before` | `365` | replays before the change in the study |
| `--repeats` | `200` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--fail-on-alarm` | flag | exit with status 1 on an alarm |

## cascade

Small to large provider cascade with a confidence gate.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `500` | number of synthetic rows |
| `--gate` | `verbal` | confidence that decides on escalation; one of `verbal`, `agreement` |
| `--small-error` | `0.08` | rules only |
| `--large-error` | `0.02` | rules only |
| `--provider` | `rules` | 'rules' or 'openai' |
| `--small-model` |  | model name of the small provider |
| `--large-model` |  | model name of the large provider |
| `--small-prices` | `0.00015 0.0006` | small provider, price per 1,000 prompt and output tokens |
| `--large-prices` | `0.0025 0.01` | large provider, price per 1,000 prompt and output tokens |
| `--versions` | `1 2` | agreement prompts |
| `--batch` | `500` | batch the budget is for |
| `--tolerance` | `0.01` | accepted accuracy gap to the large provider |
| `--budgets` |  | YAML of task budgets; configs/llm_budgets.yaml if absent |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## challenge

Champion-challenger comparison.

| Argument | Default | Description |
| --- | --- | --- |
| `data` | required | labeled out-of-sample CSV |
| `--champion` | required | bundle of the model in use |
| `--challenger` | required | bundle of the candidate model |
| `--config` |  | YAML configuration; package defaults if absent |
| `--auc-margin` | `0.005` | non-inferiority margin for the AUC difference |
| `--n-boot` | `1000` | bootstrap replicates |
| `--output` |  | write the Markdown report |

## checklist

Validation checklist from a saved run.

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | development data, overrides config |
| `--holdout` |  | defaults to holdout.csv by model |
| `--scoring` |  | recent applications, no target |
| `--min-auc` | `0.65` | lowest acceptable holdout AUC |
| `--output-dir` | `artifacts/checklist` | directory for the output files |
| `--fail-on-fail` | flag | exit with status 1 when an item fails |

## chunking-study

Chunking strategies for retrieval.

| Argument | Default | Description |
| --- | --- | --- |
| `--retriever` | `bm25` | retriever used for every chunking; one of `tfidf`, `bm25`, `lsa` |
| `--k` | `3` | number of retrieved sections |
| `--budget` | `120` | context words |
| `--n-boot` | `2000` | bootstrap replicates |
| `--output` |  | output file |

## claim-filter

Cut-off that bounds unsupported claims in answers.

| Argument | Default | Description |
| --- | --- | --- |
| `--labels` |  | CSV of reviewed claims with answer, score and supported; without it the simulation study runs |
| `--alpha` | `0.02 0.05 0.1` | bounds on the unsupported share of an answer |
| `--sizes` | `50 200 1000` | labeled answers per calibration sample |
| `--n-test` | `2000` | simulated test answers |
| `--repeats` | `200` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## collinearity

VIF, correlation clusters and signs.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | overrides data.path |
| `--vif-threshold` | `10.0` | variance inflation factor that is flagged |
| `--corr-threshold` | `0.8` | absolute Spearman correlation that joins a cluster |
| `--output` |  | write the Markdown report |
| `--fail-on-finding` | flag | exit with status 1 on any finding |

## commentary

Verified monitoring commentary.

| Argument | Default | Description |
| --- | --- | --- |
| `reference` | required | CSV of the reference sample |
| `current` | required | CSV of the current sample |
| `--model` |  | adds score PSI and performance |
| `--provider` | `rules` | rules, mock or openai |

## compare

Compare models on one split.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | labeled CSV; overrides data.path |
| `--output-dir` |  | directory for the output files |
| `--models` | `logistic scorecard hist_gbm xgboost lightgbm` | models from the registry |
| `--monotone` | flag | monotonic constraints for GBMs |
| `--n-boot` | `0` | bootstrap intervals for all metrics |

## competing-risks

Default and prepayment as competing risks.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `20000` | loans per sample |
| `--pd-24` | `0.15` | 24-month PD of the simulated accounts |
| `--prepay` |  | 24-month prepayment probability; the settings of the study if absent |
| `--risk-link` | `0.5` | strength with which low-risk loans prepay more often, with --prepay |
| `--hidden` | `0.0` | factor absent from the data that drives both exits, with --prepay |
| `--repeats` | `5` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## complaints

Complaint routing against TF-IDF.

| Argument | Default | Description |
| --- | --- | --- |
| `--provider` | `rules` | rules, mock or openai |
| `--n-train` | `600` | complaints in the training sample |
| `--n-test` | `400` | complaints in the test sample |
| `--train-hard-rate` | `0.3` | share of paraphrases in the training sample |
| `--test-hard-rate` | `0.3` | share of paraphrases in the test sample |
| `--n-boot` | `1000` | bootstrap replicates |
| `--seed` | `0` | random seed |
| `--show-confusion` | flag | print the confusion matrix |

## confidence

Verbalized against agreement-based extraction confidence.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `500` | number of synthetic rows |
| `--error-rate` | `0.1` | simulated error probability per field and run |
| `--runs` | `5` | simulated agreement runs |
| `--provider` | `rules` | 'rules' or an LLM provider |
| `--versions` | `1 2` | agreement prompts |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## conformal

Conformal sets and Venn-Abers intervals.

| Argument | Default | Description |
| --- | --- | --- |
| `data` | required | labeled CSV not used for training |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--cal-size` | `0.5` | share of the rows used for calibration |
| `--alpha` | `0.05 0.1 0.2` | error levels of the prediction sets |
| `--seed` | `0` | random seed |

## consistency

Detection of misstated application fields.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `1000` | number of synthetic rows |
| `--misstatement-rate` | `0.3` | share of applications that misstate a field |
| `--missing-rate` | `0.15` | probability that a field is not stated |
| `--hard-rate` | `0.3` | share of phrasings the rules do not cover |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## context-study

Retrieved sections against the full policy.

| Argument | Default | Description |
| --- | --- | --- |
| `--retrievers` | `tfidf bm25` | retrievers to compare; one of `tfidf`, `bm25`, `dense` |
| `--k` | `1 2 3 5` | number of retrieved sections |
| `--provider` | `rules` | 'rules' for the extractive reader |

## cost-sensitive

Cost-weighted training against cut-off choice.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled data; synthetic if absent |
| `--n` | `50000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--models` | `logistic hist_gbm` | models from the registry |
| `--margin` | `0.08` | margin earned on a good loan, share of exposure |
| `--lgd-secured` | `0.25` | LGD of applicants with a real estate loan |
| `--lgd-unsecured` | `0.55` | LGD of the other applicants |
| `--n-boot` | `500` | bootstrap replicates |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## demo-selection

Few-shot examples for extraction.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `300` | number of synthetic rows |
| `--pool` | `300` | labeled applications |
| `--shots` | `1 2 4 8` | examples per prompt |
| `--hard-rate` | `0.3` | share of phrasings the rules do not cover |
| `--provider` | `rules` | 'rules' for the offline learner |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## draft-card

Model card sections from a training run.

| Argument | Default | Description |
| --- | --- | --- |
| `metrics` |  | metrics.json of a run |
| `--provider` | `rules` | rules, mock or openai |
| `--top-k` | `5` | drivers to describe |
| `--output` |  | write the draft to this file |
| `--eval` | flag | evaluate the sentence check |

## drift

PSI of each input between two samples.

| Argument | Default | Description |
| --- | --- | --- |
| `reference` | required | CSV of the reference sample |
| `current` | required | CSV of the current sample |
| `--output` |  | output file |
| `--fail-on-drift` | flag | exit with status 1 when an input has drifted |

## ecl

IFRS 9 style staging and expected credit loss.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `4000` | accounts in the loan book |
| `--n-history` | `6000` | simulated histories behind the hazard model |
| `--lgd` | `0.45` | loss given default |
| `--relative` | `2.0` | minimum ratio of lifetime PDs for stage 2 |
| `--absolute` | `0.01` | minimum absolute rise in lifetime PD for stage 2 |
| `--seed` | `0` | random seed |
| `--output` |  | per-account table as CSV |

## emp

Expected maximum profit against AUC.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | labeled CSV; overrides data.path |
| `--output-dir` |  | directory for the output files |
| `--models` | `logistic scorecard hist_gbm` | models from the registry |
| `--prior` |  | portfolio default rate |
| `--p0` | `0.55` | mass at no loss |
| `--p1` | `0.1` | mass at total loss |
| `--roi` | `0.2644` | return on a good loan |
| `--n-boot` | `500` | bootstrap replicates |

## expected-performance

Performance before outcomes are known.

| Argument | Default | Description |
| --- | --- | --- |
| `current` |  | applicants to assess, with or without outcomes; the study if absent |
| `--reference` | `artifacts/holdout.csv` | labeled holdout of the development sample |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--config` |  | YAML configuration; package defaults if absent |
| `--n` | `5000` | current applicants per sample |
| `--repeats` | `100` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## export-onnx

ONNX export with a parity check.

| Argument | Default | Description |
| --- | --- | --- |
| `model` | required | model bundle |
| `output` | required | output file |
| `--data` |  | rows for the parity check |
| `--tol` | `0.0001` | largest export error |

## extract-eval

Field extraction accuracy on synthetic applications.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `500` | number of synthetic rows |
| `--missing-rate` | `0.15` | probability that a field is not stated |
| `--hard-rate` | `0.3` | share of fields stated with phrasings the rule baseline does not cover |
| `--provider` | `rules` | 'rules' for the rule-based baseline, otherwise an LLM provider |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## fairness-mitigation

Profit cost of fairness constraints by age band.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled CSV; synthetic if omitted |
| `--n` | `20000` | number of synthetic rows |
| `--ratio` | `0.8` | disparate impact floor |
| `--config` |  | YAML configuration; package defaults if absent |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## followup

Answer follow-up questions after a decline.

| Argument | Default | Description |
| --- | --- | --- |
| `--question` |  | answer one question |
| `--codes` | `DELINQ UTIL` | reason codes |
| `--change` |  | recourse from a counterfactual search; may be repeated |
| `--provider` | `grounded` | 'grounded' or 'careless' offline responders, otherwise an LLM provider |

## gam

Spline GAM shape functions and comparison.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | labeled CSV; overrides data.path |
| `--output-dir` |  | directory for the output files |
| `--knots` | `8` | spline knots per input |
| `--lam` | `10.0` | smoothing penalty |
| `--models` | `scorecard gam hist_gbm` | models from the registry |

## generate-key

Print a new random signing key.

## h-measure

H-measure under the lending costs.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | labeled data; synthetic if absent |
| `--n` | `12000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--models` | `logistic gam scorecard hist_gbm` | models from the registry |
| `--prior` |  | portfolio default rate |
| `--lgd-std` | `0.2` | uncertainty of the LGD |
| `--margin-std` | `0.03` | uncertainty of the margin |
| `--n-boot` | `500` | bootstrap replicates |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## indirect-injection

Instructions planted in policy sections and complaints.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `1000` | genuine complaints for false alarms |
| `--show-misses` | flag | list the cases the checks get wrong |
| `--seed` | `0` | random seed |

## injection-mutations

Injection screen on mutated attacks.

| Argument | Default | Description |
| --- | --- | --- |
| `--raw` | flag | screen without normalization |
| `--show-misses` | flag | list the cases the checks get wrong |

## interactions

H-statistics of the boosted model.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled data; synthetic if absent |
| `--n` | `8000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--interaction` | `0.0` | planted synthetic term |
| `--n-points` | `80` | rows at which partial dependence is evaluated |
| `--n-null` | `19` | refits under the additive model |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## inventory

Model inventory record of a bundle.

| Argument | Default | Description |
| --- | --- | --- |
| `model` | required | bundle, registry id with --registry, or record |
| `--inputs` |  | static fields (YAML) |
| `--metrics` |  | run report, default metrics.json |
| `--registry` |  | registry root |
| `--as-of` |  | date of the record, YYYY-MM-DD |
| `--output` |  | output file |
| `--check` | flag | validate a record file |

## judge-eval

Agreement and bias checks of a notice judge.

| Argument | Default | Description |
| --- | --- | --- |
| `--provider` | `rules` | rules, mock or openai |
| `--own-author` |  | author sharing the judge model |
| `--show-misses` | flag | list the cases the checks get wrong |

## judge-ppi

Pass rate from a judge and a small reviewed sample.

| Argument | Default | Description |
| --- | --- | --- |
| `--reviews` |  | CSV with judge scores and partly filled reviewer scores; without it the simulation study runs |
| `--pass-rate` | `0.9` | true share of good outputs |
| `--n-reviewed` | `200` | reviewed outputs |
| `--n-total` | `5000` | outputs judged |
| `--half-width` | `0.03` | target half-width of the interval for the sample size table |
| `--repeats` | `4000` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## label-noise

Label noise sensitivity and detection.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | clean data; synthetic if absent |
| `--n` | `10000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--rates` | `0.0 0.02 0.05 0.1 0.2` | label flip rates |
| `--driver` | `age` | input of feature-dependent noise |
| `--strength` | `-2.0` | slope of the flip or missingness probability in its driver |
| `--repeats` | `5` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## leakage-audit

Leakage and sample overlap screens.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | overrides data.path |
| `--auc-threshold` | `0.9` | single-feature AUC reported as a probable leak |
| `--tolerance` | `0.05` | near-duplicate distance |
| `--output` |  | write the Markdown report |
| `--fail-on-finding` | flag | exit with status 1 on any finding |

## learning-curve

Metrics against training sample size.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled data; synthetic if absent |
| `--n` | `20000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--sizes` | `250 500 1000 2000 4000 8000 14000` | training sizes; larger than the pool are dropped |
| `--repeats` | `5` | repetitions with new random draws |
| `--delta` | `0.005` | gap to the asymptote |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## lgd

Two-stage LGD model and downturn LGD.

| Argument | Default | Description |
| --- | --- | --- |
| `--years` | `20` | annual cohorts |
| `--obligors` | `4000` | accounts per year |
| `--downturn-share` | `0.1` | share of years that count as downturn |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## llm-budget

Notice generation under a cached, budgeted client.

| Argument | Default | Description |
| --- | --- | --- |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--passes` | `2` | repeat the case set |
| `--budgets` |  | YAML of budgets per task |
| `--cache` |  | SQLite file for the cache |
| `--price-prompt` | `0.00015` | per 1k tokens |
| `--price-completion` | `0.0006` | per 1k tokens |

## low-default

PD bounds for grades with few defaults.

| Argument | Default | Description |
| --- | --- | --- |
| `--accounts` | `1500 2500 3000 1500 500` | accounts per grade, best grade first |
| `--defaults` | `0 1 4 8 6` | defaults per grade |
| `--confidence` | `0.9` | one-sided confidence of the upper bound |
| `--rho` | `0.12` | asset correlation |
| `--lgd` | `0.45` | loss given default |
| `--asset-class` | `other_retail` | IRB asset class of the capital formula; one of `corporate`, `mortgage`, `revolving`, `other_retail` |
| `--true-pds` | `0.0005 0.001 0.002 0.005 0.015` | grade PDs of the coverage simulation |
| `--n-sim` | `2000` | simulated years; 0 skips the study |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## missing-data

Missingness mechanisms and imputation.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | complete data; synthetic if absent |
| `--n` | `10000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--columns` | `rev_util monthly_inc late_30_59` | inputs that lose values |
| `--rate` | `0.3` | share of values removed |
| `--strength` | `2.0` | slope of the flip or missingness probability in its driver |
| `--repeats` | `5` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## moc

Long-run default rate, margin of conservatism and capital.

| Argument | Default | Description |
| --- | --- | --- |
| `--years` | `20` | annual cohorts |
| `--obligors` | `5000` | accounts in year one |
| `--growth` | `0.05` | yearly volume growth |
| `--confidence` | `0.9` | one-sided confidence of the upper bound |
| `--moc-a` | `0.0` | data deficiencies |
| `--moc-b` | `0.0` | methodology |
| `--lgd` | `0.45` | loss given default |
| `--n` | `4000` | accounts to calibrate |
| `--study-years` | `400` | years simulated for the coverage study |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## monitor

Drift, calibration and alert report.

| Argument | Default | Description |
| --- | --- | --- |
| `reference` | required | sample with outcomes, usually the holdout |
| `current` | required | CSV of the current sample |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--registry` |  | registry root; overrides --model |
| `--stage` | `production` | stage to monitor |
| `--thresholds` |  | YAML of amber and red limits |
| `--output-dir` |  | directory for the output files |
| `--fail-on` | `red` | lowest alert level that gives exit status 1; one of `amber`, `red`, `none` |

## multicalibration

Calibration of intersecting segments and its repair.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--interactions` | `0.0 2.0` | strengths of the utilization by age effect missing from the model |
| `--n` | `30000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--repeats` | `20` | repetitions with new random draws |
| `--top` | `6` | segments printed |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## multiplicity

Decisions across near-optimal models.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled data; synthetic if absent |
| `--n` | `10000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--epsilons` | `0.0 0.0025 0.005 0.01 0.02` | AUC tolerances of the Rashomon set |
| `--resamples` | `6` | fits per configuration |
| `--cutoff` |  | break-even if absent |
| `--lgd` | `0.45` | loss given default |
| `--margin` | `0.08` | margin earned on a good loan, share of exposure |
| `--reference-epsilon` | `0.005` | AUC tolerance of the tables by PD band |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## noise-robustness

Extraction and notices on noisy text.

| Argument | Default | Description |
| --- | --- | --- |
| `--rates` | `0 0.02 0.05 0.1 0.2` | noise rates |
| `--kinds` | `typo ocr truncation` | kinds of noise; one of `typo`, `ocr`, `truncation` |
| `--n` | `200` | applications |
| `--repeats` | `20` | noisy copies per draft |
| `--provider` | `rules` | rules, mock or openai |
| `--seed` | `0` | random seed |

## notice-attacks

Adversarial evaluation of the notice validator.

| Argument | Default | Description |
| --- | --- | --- |
| `--show-misses` | flag | list the cases the checks get wrong |

## notice-es

Spanish notice checked by back-translation.

| Argument | Default | Description |
| --- | --- | --- |
| `--codes` | `DELINQ UTIL` | reason codes of the notice |
| `--provider` | `rules` | rules, mock or openai |
| `--eval` | flag | evaluate the checks |
| `--show-misses` | flag | list the cases the checks get wrong |

## off-policy

Value of a new cut-off from logged decisions.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--current` | `0.08` | PD cut-off in use |
| `--proposed` |  | PD cut-off to evaluate; the break-even PD if absent |
| `--explore` | `0.0 0.05 0.1 0.25 0.5` | shares approved at random between the two cut-offs |
| `--n-log` | `20000` | logged applicants |
| `--n-population` | `200000` | applicants that define the true profit |
| `--hidden-signal` | `0.25` | outcome information used by the old policy and absent from the data |
| `--repeats` | `1000` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## oot

Out-of-time validation by application month.

| Argument | Default | Description |
| --- | --- | --- |
| `data` | required | labeled CSV |
| `--cutoff` | required | first out-of-time month YYYY-MM |
| `--model` | `logistic` | model from the registry |
| `--start` | `2019-01` | first synthetic vintage |
| `--n-months` | `24` | number of synthetic application months |
| `--shift` | `0.0` | synthetic drift |
| `--seed` | `0` | random seed |
| `--output-dir` | `artifacts` | directory for the output files |

## pd-attribution

Change in mean PD by input group.

| Argument | Default | Description |
| --- | --- | --- |
| `reference` | required | CSV of the reference sample |
| `current` | required | CSV of the current sample |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--registry` |  | registry root; overrides --model |
| `--stage` | `production` | registry stage |
| `--n-pairs` | `100000` | row pairs sampled when there are more |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## pii-eval

Redaction of personal data in applications.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `500` | number of synthetic rows |
| `--rate` | `0.5` | per entity type |
| `--hard-rate` | `0.2` | share of phrasings the rules do not cover |
| `--decoy-rate` | `0.3` | share of applications with a sentence that looks personal |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## policy-diff

Checked summary of policy changes.

| Argument | Default | Description |
| --- | --- | --- |
| `--old` |  | old policy markdown |
| `--new` |  | new policy markdown |
| `--provider` | `faithful` | 'faithful' or 'careless' offline responders, otherwise an LLM provider |

## policy-manifest

Check or approve the text of the policy sections.

| Argument | Default | Description |
| --- | --- | --- |
| `--policy-dir` |  | policy directory; the packaged one if absent |
| `--update` | flag | approve the current text of all sections |

## policy-qa

Policy question answering and faithfulness.

| Argument | Default | Description |
| --- | --- | --- |
| `--question` |  | answer one question |
| `--provider` | `rules` | 'rules' for the extractive baseline, otherwise an LLM provider |
| `--judge` |  | provider for the claim judge |
| `--k` | `3` | number of retrieved sections |
| `--claim-cutoff` |  | show only claims of --question scored above this value |

## power

Sample sizes for AUC and calibration tests.

| Argument | Default | Description |
| --- | --- | --- |
| `--aucs` | `0.72 0.8` | development AUC values |
| `--drops` | `0.02 0.05` | falls in AUC to detect |
| `--default-rates` | `0.5 0.05` | sample default rates |
| `--pds` | `0.005 0.02 0.1` | grade PDs |
| `--multipliers` | `1.25 1.5 2.0` | true default rate as a multiple of the grade PD |
| `--power` | `0.8` | required power |
| `--alpha` | `0.05` | significance level |

## pricing

Risk-based margins against a single margin.

| Argument | Default | Description |
| --- | --- | --- |
| `--selection` | `0.0 1.0 2.0` | effect of the hidden risk trait on take-up |
| `--n-test` | `10000` | offers of the price test |
| `--n` | `10000` | applicants that are priced |
| `--max-margin` |  | largest margin allowed |
| `--config` |  | YAML configuration; package defaults if absent |
| `--repeats` | `50` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## prompt-power

Sample size and stopping rules for prompt comparisons.

| Argument | Default | Description |
| --- | --- | --- |
| `--gains` | `0.0 0.02 0.05 0.1` | true differences in success rate |
| `--discordance` | `0.15` | share of cases on which the versions differ |
| `--n-cases` | `1000` | cases available |
| `--batch` | `20` | cases between looks |
| `--power` | `0.8` | required power |
| `--alpha` | `0.05` | significance level |
| `--repeats` | `10000` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## prompt-regression

Prompt lock and snapshot check.

| Argument | Default | Description |
| --- | --- | --- |
| `--update-lock` | flag | lock new versions |
| `--update-snapshots` | flag | rewrite stored snapshots |

## prompt-report

Compare prompt versions on a task.

| Argument | Default | Description |
| --- | --- | --- |
| `--task` | `extraction` | task whose prompts are compared; one of `notices`, `extraction` |
| `--versions` | `1 2` | prompt versions to compare |
| `--provider` | `rules` | 'rules' for the offline baselines, otherwise an LLM provider |
| `--output` |  | output file |
| `--sequential` | flag | stop as soon as two versions are shown to differ |
| `--batch` | `20` | cases between looks |
| `--alpha` | `0.05` | significance level |

## proxy-disparity

Approval disparity without the protected attribute.

| Argument | Default | Description |
| --- | --- | --- |
| `decisions` |  | CSV with one row per applicant; the study if absent |
| `--approved` | `approved` | column of 0/1 decisions |
| `--proxy` | `proxy` | column with the probability of membership |
| `--max-gap` | `0.2` | largest approval gap assumed between the groups at equal proxy |
| `--config` |  | YAML configuration; package defaults if absent |
| `--n` | `20000` | applicants per sample |
| `--repeats` | `100` | repetitions with new random draws |
| `--n-boot` | `500` | bootstrap replicates |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## rating-stability

Grade migration across refits.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | CSV to analyse; synthetic if omitted |
| `--n` | `40000` | synthetic rows |
| `--base-rate` | `0.1` | default rate of the synthetic data |
| `--months` | `24` | number of monthly vintages |
| `--shift` | `0.0` | drift of utilization over the vintages |
| `--window` | `12` | training months per refit |
| `--step` | `2` | months between refits |
| `--panel-months` | `4` | months of the common out-of-time panel |
| `--model` | `logistic` | model from the registry |
| `--grades` | `8` | grades of the master scale |
| `--pd-min` | `0.01` | lower end of the master scale |
| `--pd-max` | `0.5` | upper end of the master scale |
| `--seed` | `0` | random seed |
| `--output-dir` | `reports/rating_stability` | directory for the output files |

## readability

Reading level of adverse action notices.

| Argument | Default | Description |
| --- | --- | --- |
| `--text` |  | measure this text only |
| `--language` | `en` | of the text; one of `en`, `es` |
| `--max-grade` | `8.0` | Flesch-Kincaid grade, English |
| `--min-index` | `55.0` | Szigriszt-Pazos index, Spanish |
| `--max-words` | `25` | words per sentence |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--versions` | `1 2` | prompt versions to compare |
| `--output` |  | output file |

## reason-stability

Stability of reason codes to noise and refits.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled CSV; synthetic if omitted |
| `--n` | `6000` | number of synthetic rows |
| `--models` | `logistic scorecard` | models from the registry |
| `--noise` | `0.01 0.05 0.1` | standard deviations of the multiplicative noise |
| `--repeats` | `5` | repetitions with new random draws |
| `--refits` | `5` | bootstrap refits |
| `--n-eval` | `500` | applicants whose reasons are compared |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## registry

Register bundles and move them between stages.

| Argument | Default | Description |
| --- | --- | --- |
| `action` | required | what to do with the registry; one of `list`, `register`, `promote`, `archive`, `restore`, `rollback`, `history`, `resign`, `verify` |
| `target` |  | bundle file to register, or bundle id |
| `--root` | `artifacts/registry` | registry directory |
| `--reason` |  | recorded with the transition |

## reject-inference

Reject inference study on synthetic applicants.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `20000` | number of synthetic rows |
| `--base-rate` | `0.12` | default rate of the synthetic data |
| `--approval-rate` | `0.6` | share of applicants approved |
| `--hidden-signal` | `0.25` | outcome information used by the old policy and absent from the data |
| `--inflation` | `1.5` | parceling factor |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## repair-stats

Schema validation and repair rates of LLM outputs.

| Argument | Default | Description |
| --- | --- | --- |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--max-repairs` | `2` | repair rounds per reply |
| `--fault-rate` | `0.0` | simulated faults per call |
| `--repeat` | `1` | repeat the case sets |
| `--seed` | `0` | random seed |
| `--output` |  | CSV for the statistics table |

## report

HTML validation report for a saved model.

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--data` | `artifacts/holdout.csv` | labeled out-of-sample CSV |
| `--metrics` |  | metrics.json of the run; next to the model |
| `--config` |  | YAML configuration; package defaults if absent |
| `--n-boot` | `500` | bootstrap replicates |
| `--note` |  | text shown under the title |
| `--output` | `artifacts/validation_report.html` | output file |

## reproduce

Retrain and compare repeated runs.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | overrides data.path |
| `--model` | `logistic` | model from the registry |
| `--seed` |  | overrides the config seed |
| `--runs` | `2` | number of training runs |
| `--atol` | `1e-08` | largest accepted difference between runs |
| `--output` |  | write the Markdown report |

## retrieval-eval

Lexical, dense and hybrid policy retrieval.

| Argument | Default | Description |
| --- | --- | --- |
| `--k` | `3` | number of retrieved sections |
| `--baseline` | `tfidf` | retriever the others are compared with |
| `--n-boot` | `2000` | bootstrap replicates |
| `--output` |  | output file |

## score

Batch-score a CSV with a saved model.

| Argument | Default | Description |
| --- | --- | --- |
| `input` | required | CSV of applicants |
| `output` | required | output file |
| `--model` | `artifacts/model.joblib` | model bundle |
| `--target-rate` |  | portfolio default rate |
| `--source-rate` | `0.5` | rate the PDs are calibrated to; 0.5 for balanced class weights |

## segmentation

Thin-file against pooled models.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | CSV to analyse; synthetic if omitted |
| `--n` | `20000` | synthetic rows |
| `--heterogeneity` | `0.0 1.0` | differences between the segment coefficients |
| `--max-open-credit` | `5` | most open credit lines of a thin file |
| `--C` | `1.0` | inverse regularization strength |
| `--seed` | `0` | random seed |
| `--output-dir` | `reports/segmentation` | directory for the output files |

## selection-stability

Stability of feature selection by bootstrap.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled data; synthetic if absent |
| `--n` | `10000` | number of synthetic rows |
| `--base-rate` | `0.15` | default rate of the synthetic data |
| `--C` | `0.002 0.005 0.02 0.1` | inverse penalties of the L1 selectors |
| `--iv-threshold` | `0.02` | Information Value required by the screen |
| `--top-k` | `5` | features kept by the ranked screen |
| `--n-boot` | `50` | bootstrap samples |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## selective-extract

Extraction with abstention by run agreement.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `500` | number of synthetic rows |
| `--runs` | `3` | simulated runs (rules) |
| `--error-rate` | `0.1` | per run (rules) |
| `--versions` | `1 2` | prompt versions |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--target` | `0.99` | accuracy to certify |
| `--alpha` | `0.05` | one minus the confidence of the accuracy bound |
| `--seed` | `0` | random seed |

## self-consistency

Agreement of sampled notices as a flag.

| Argument | Default | Description |
| --- | --- | --- |
| `--k` | `3 5 10 20` | notices sampled per draft |
| `--repeats` | `5` | repetitions with new random draws |
| `--target` | `0.05` | honest flag rate |
| `--invention-rate` | `0.3` | share of sampled notices with an invented sentence |
| `--seed` | `0` | random seed |

## sequential

CUSUM and EWMA run lengths by simulation.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | CSV to score; synthetic if omitted |
| `--n` | `10000` | synthetic rows |
| `--batch-size` | `200` | applicants per monitored batch |
| `--horizon` | `300` | batches per simulated stream |
| `--tilts` | `0.0 0.05 0.1` | population shifts on the log-odds scale |
| `--odds-ratios` | `1.0 1.1 1.25` | factors on the true default odds |
| `--k` | `0.5` | CUSUM allowance |
| `--h` | `4.0` | CUSUM decision limit |
| `--lam` | `0.2` | EWMA weight of the latest batch |
| `--L` | `3.0` | EWMA limit in standard deviations |
| `--n-sim` | `200` | simulated streams per scenario |
| `--seed` | `0` | random seed |
| `--output-dir` | `artifacts/sequential` | directory for the output files |

## shadow-report

Champion-challenger disagreement.

| Argument | Default | Description |
| --- | --- | --- |
| `log` | `artifacts/shadow.jsonl` | shadow log in JSON Lines |

## sign-bundle

Sign a bundle manifest with CREDIT_RISK_SIGNING_KEY.

| Argument | Default | Description |
| --- | --- | --- |
| `model` | required | model bundle |

## surrogate

Global surrogate tree fidelity by depth.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | CSV to analyse; synthetic if omitted |
| `--n` | `16714` | synthetic rows |
| `--model` | `hist_gbm` | model from the registry |
| `--depths` | `1 2 3 4 5 6 8` | tree depths to compare |
| `--rules-depth` | `3` | depth of the tree whose rules are printed |
| `--approval-rate` | `0.7` | share of applicants approved |
| `--min-samples-leaf` | `50` | fewest borrowers per leaf |
| `--test-size` | `0.2` | share of rows held out |
| `--seed` | `0` | random seed |
| `--output-dir` | `reports/surrogate` | directory for the output files |

## survival

Time-to-default model on synthetic performance data.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `20000` | number of simulated accounts |
| `--pd-24` | `0.15` | 24-month PD of the simulated accounts |
| `--censor-rate` | `0.03` | monthly probability of leaving observation without default |
| `--horizons` | `12 24 36` | evaluation horizons in months |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## synthesize

Write a synthetic dataset.

| Argument | Default | Description |
| --- | --- | --- |
| `output` | required | output file |
| `--n` | `5000` | number of synthetic rows |
| `--base-rate` | `0.5` | default rate of the synthetic data |
| `--seed` | `0` | random seed |

## temporal-cv

Time-ordered against random folds under drift.

| Argument | Default | Description |
| --- | --- | --- |
| `--n-per-vintage` | `1000` | applicants per vintage |
| `--n-vintages` | `12` | number of vintages |
| `--n-future` | `2` | held-out last vintages |
| `--min-train` | `4` | vintages in the first fold |
| `--models` | `logistic hist_gbm` | model families |
| `--half-lives` | `none 8 4 2` | recency weight half-lives in vintages, or none |
| `--repeats` | `3` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## term-structure

12-month, lifetime and annual PD from the hazard.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `5000` | number of simulated accounts |
| `--max-months` | `60` | last month of the term structure |
| `--seed` | `0` | random seed |
| `--output` |  | per-account PDs as CSV |

## text-ablation

Ablation of text embedding features.

| Argument | Default | Description |
| --- | --- | --- |
| `--data` |  | labeled CSV; synthetic if omitted |
| `--n` | `5000` | synthetic sample size |
| `--signals` | `0.0 0.5 1.0` | strengths of the link between text and outcome |
| `--learners` | `logistic hist_gbm` | models fitted on each feature set |
| `--dims` | `8 16` | embedding dimensions |
| `--backend` | `tfidf` | text encoder; one of `tfidf`, `sbert` |
| `--folds` | `5` | cross-validation folds |
| `--repeats` | `2` | repetitions with new random draws |
| `--seed` | `0` | random seed |
| `--output` |  | output file |

## text-fairness

Effect of protected details in applications and complaints.

| Argument | Default | Description |
| --- | --- | --- |
| `--n` | `200` | applications and complaints |
| `--provider` | `rules` | 'rules' for the offline baseline, otherwise an LLM provider |
| `--responder` | `rules unstable biased` | offline models to audit; one of `rules`, `unstable`, `biased` |
| `--rate` | `0.1` | share of replies the faults change |
| `--seed` | `0` | random seed |
| `--output-dir` |  | directory for the output files |

## train

Fit the model and write metrics.

| Argument | Default | Description |
| --- | --- | --- |
| `--config` |  | YAML configuration; package defaults if absent |
| `--data` |  | overrides data.path |
| `--output-dir` |  | directory for the output files |

## validate

Check a CSV against the schema.

| Argument | Default | Description |
| --- | --- | --- |
| `data` | required | CSV to check |
| `--no-target` | flag | scoring file |

## verify-bundle

Integrity checks of a model bundle.

| Argument | Default | Description |
| --- | --- | --- |
| `model` | required | model bundle |
| `--allow-version` | flag | accept another minor version |
| `--data` |  | check the training data hash |
| `--config` |  | check the configuration hash |
