# Credit Risk Modeling: Two-Year Delinquency Prediction

[![CI](https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

This project estimates the probability that a borrower becomes 90 or more days past due within two years, and turns that estimate into a lending decision that can be explained, monitored and communicated. It started as an exploratory notebook on the Credit Risk Benchmark Dataset and is now a tested Python package with six model families and a stacked ensemble, calibration and cost-based cut-offs, attribution-based reason codes, fairness and drift checks, a scoring API, and an LLM layer that drafts adverse action notices and analyst summaries and reads structured fields from free-text applications, all under strict grounding checks.

## Contents

- [What the project does](#what-the-project-does)
- [Results](#results)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [Methodology](#methodology)
- [LLM decision support](#llm-decision-support)
- [Serving](#serving)
- [Testing and CI](#testing-and-ci)
- [Releases](#releases)
- [Limitations](#limitations)
- [References](#references)

## What the project does

| Area | Implementation |
| --- | --- |
| Data | Schema validation with hard errors and soft warnings, synthetic data generator with the same schema for tests |
| Features | Ratio features, a weighted delinquency severity score, log transforms, Weight of Evidence binning with Information Value, dense embeddings of loan-purpose text (LSA or Sentence-BERT) |
| Models | L1 logistic regression, WoE scorecard with points scaling, histogram gradient boosting, XGBoost, LightGBM, optional monotonic constraints on the boosting models, PyTorch MLP with piecewise linear encoding of numerical inputs, penalized spline GAM with shape functions and effective degrees of freedom, non-negative stacked ensemble on out-of-fold predictions, discrete-time hazard model for time to default |
| Tuning | Optuna (TPE) with nested cross-validation to separate selection from evaluation |
| Evaluation | ROC-AUC, Gini, KS, PR-AUC, lift and gain tables, DeLong test, Brier score, ECE, Hosmer-Lemeshow, Platt, isotonic and beta calibration selected by cross-validated log loss, stratified bootstrap intervals for every reported metric, out-of-time validation by application month |
| Decisions | Profit-maximizing cut-off from PD, LGD, EAD and margin, sensitivity grid and tornado analysis of the cut-off to those assumptions, Mondrian conformal sets with an approve, decline or refer rule, Venn-Abers PD intervals, cost-weighted training against applicant-level cut-offs on calibrated PDs |
| Explainability | Exact linear SHAP and TreeSHAP, reason codes grouped to borrower attributes, PDP and ICE, counterfactual explanations with actionable recourse, stability of reason codes under input noise and model refits, global surrogate trees with held-out fidelity by depth |
| Fairness | Approval rates, disparate impact and equal opportunity difference by age band, mitigation by group-specific cut-offs and reweighing with the profit cost of each constraint |
| Reporting | ROC, reliability, cumulative gain, score separation, profit curve, PDP/ICE and vintage figures built without global plotting state, self-contained HTML validation report from a saved model and its holdout sample |
| Portfolio | PD master scale with grade-level binomial and Jeffreys calibration tests, Basel IRB capital and risk-weighted assets, Monte Carlo loss distribution with VaR and expected shortfall, stress scenarios with stressed PD, loss, capital and grade migration, point-in-time and through-the-cycle calibration, 12-month, lifetime and forward PD term structure from the hazard model, IFRS 9 style staging with 12-month and lifetime expected credit loss, two-stage LGD (cure and loss given no cure) with downturn LGD by observed downturn years, a macro-conditioned model and the Frye-Jacobs link, long-run average default rate with a margin of conservatism and its effect on capital |
| Model risk | Leakage audit with a single-feature AUC screen, post-outcome column names and train-test duplicate rows, adversarial validation of development against scoring samples with shift drivers and importance weights, variance inflation factors, correlation clusters and coefficient sign checks against the expected direction of risk, validation checklist generated from a run with every item linked to its evidence, reproducibility check that retrains from the same data, configuration and seed, segmentation analysis of thin-file borrowers, rating stability and grade migration across refits, sensitivity to label noise with confident learning detection of suspect labels, predictive multiplicity of near-optimal models with decision ambiguity and discrepancy, stability of feature selection across bootstrap samples, learning curves with an inverse power law projection of the gain from more data, time-ordered against random cross-validation for model selection under drift |
| Monitoring | PSI and characteristic stability, scheduled monitoring job with amber and red alerts on drift, calibration and discrimination, CUSUM and EWMA charts on the score and on observed against expected defaults with simulated run lengths, champion-challenger tests with swap-set analysis, run fingerprints, MLflow tracking with a JSON fallback |
| Serving | Batch scoring CLI, FastAPI service with request validation and a versioned schema checked for backward compatibility, shadow scoring of a challenger bundle with a disagreement report, structured JSON request logs free of personal data, request size and per-client rate limits, Docker Compose stack, Streamlit app for scoring and explaining one applicant |
| LLM | Provider-agnostic client, versioned prompts, grounded adverse action notices with a self-consistency check over sampled notices, Spanish notices verified by back-translation, hybrid lexical and dense retrieval over credit policy with a chunking study, redaction of personal data before any prompt, policy question answering with claim-level faithfulness scoring, structured field extraction with quote-level grounding and nearest-neighbour selection of few-shot examples, routing of customer complaints to regulatory categories against a TF-IDF baseline, answers to follow-up questions after a decline restricted to the reason codes and recourse, with refusal of prohibited-basis and out-of-scope questions, summaries of policy changes checked against a structural diff, consistency checks against bureau data, LLM judge checked for agreement with reviewers (Cohen's kappa), position bias and self-preference, monitoring commentary and model card sections with every number checked against its source table and unverified sentences removed, schema validation with a bounded repair loop, evaluation harness, prompt injection screening |

## Results

### Exploration notebook (benchmark data)

`notebooks/01_exploration_and_baseline.ipynb` documents the original analysis. Logistic regression on the raw attributes reached ROC-AUC 0.73. Adding engineered features raised it to 0.835 on the held-out test set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression, raw features | 0.66 | 0.68 | 0.60 | 0.64 | 0.73 |
| Logistic regression, engineered features | 0.760 | 0.759 | 0.760 | 0.760 | 0.835 |

The notebook fitted the scaler on the full dataset before splitting. The package moves scaling inside the pipeline, so these figures are a reference point rather than the final estimate.

### Validation figures (synthetic data)

`notebooks/02_validation_figures.ipynb` fits the logistic model, the scorecard and histogram boosting on 8,000 synthetic borrowers with a 15% default rate and draws the figures of a validation pack: ROC and cumulative gain curves, score separation, reliability before and after the prior-shift correction, bootstrap intervals, the profit curve against the break-even PD, ICE curves, approval rates by age band and performance by vintage under synthetic drift. Every figure comes from `credit_risk.reporting.figures`, so the same calls work on the benchmark data. The notebook is re-executed with `make notebooks` and its outputs describe the generator only.

### Package pipeline

Results to be filled from a full run on the benchmark data with `credit-risk train` and `credit-risk compare`. The comparison table reports discrimination, calibration, DeLong p-values against the best model and realized profit at the chosen cut-off.

### Text embedding ablation (synthetic data)

The table below comes from synthetic data only: 5,000 generated borrowers with generated purpose text, 16 LSA components, 5-fold cross-validation repeated twice. It checks that the ablation detects incremental signal when the generator puts it there and finds none when $\gamma = 0$. It says nothing about the value of text on real applications.

| Signal $\gamma$ | Learner | AUC, structured | AUC, structured + text | Gain | Corrected $t$-test p |
| --- | --- | --- | --- | --- | --- |
| 0.0 | Logistic | 0.732 | 0.731 | -0.001 | 0.54 |
| 0.0 | HistGBM | 0.710 | 0.708 | -0.002 | 0.58 |
| 0.5 | Logistic | 0.732 | 0.756 | 0.024 | < 0.001 |
| 0.5 | HistGBM | 0.710 | 0.745 | 0.035 | < 0.001 |
| 1.0 | Logistic | 0.732 | 0.839 | 0.106 | < 0.001 |
| 1.0 | HistGBM | 0.710 | 0.834 | 0.124 | < 0.001 |

Reproduce with `credit-risk text-ablation --n 5000 --dims 16 --seed 0`.

### Reject inference (synthetic data)

20,000 generated applicants with a 12% default rate, of whom a historical policy approved 60%. In the MAR setting the policy uses observed attributes only; in the MNAR setting it also uses a hidden variable correlated with default (`--hidden-signal 0.25`). Models are logistic regressions evaluated on a 30% holdout of all applicants, where the true outcomes of rejects are known. The observed bad rate of the held-out rejects is 0.208 (MAR) and 0.223 (MNAR).

| Method | AUC, MAR | Mean PD of rejects, MAR | AUC, MNAR | Mean PD of rejects, MNAR |
| --- | --- | --- | --- | --- |
| Oracle (all outcomes) | 0.780 | 0.208 | 0.792 | 0.204 |
| Known good/bad only | 0.778 | 0.199 | 0.785 | 0.111 |
| Reweighting | 0.780 | 0.222 | 0.763 | 0.101 |
| Fuzzy augmentation | 0.778 | 0.199 | 0.785 | 0.111 |
| Hard cut-off | 0.781 | 0.494 | 0.791 | 0.407 |
| Parceling, factor 2 | 0.781 | 0.337 | 0.790 | 0.197 |

When selection depends only on observed attributes, the approved-only model is close to the oracle and no method improves it. When the old policy used information not in the data, the approved-only model understates the PD of rejects by half, and reweighting and fuzzy augmentation cannot correct it because they use the same attributes. Parceling corrects the level only because its factor happens to fit this generator; the same factor overstates reject risk by about 60% in the MAR case. Ranking changes little in either setting. Reproduce with `credit-risk reject-inference --hidden-signal 0 --inflation 2` and `--hidden-signal 0.25`.

### Time to default (synthetic data)

20,000 simulated accounts observed monthly for up to 36 months, with a true 24-month PD of 15% and a 3% monthly chance of leaving observation without default (prepayment or closure). Models are fitted on 70% of accounts and compared on the rest with the true cumulative PD of the simulator. Concordance is Harrell's C on the observed default times.

| Model | Horizon (months) | Training accounts | Mean PD | True mean PD | MAE vs true PD | C-index |
| --- | --- | --- | --- | --- | --- | --- |
| Discrete-time hazard | 12 | 14,000 | 0.094 | 0.095 | 0.005 | 0.804 |
| Discrete-time hazard | 24 | 14,000 | 0.152 | 0.152 | 0.008 | 0.804 |
| Discrete-time hazard | 36 | 14,000 | 0.171 | 0.175 | 0.010 | 0.804 |
| Binary, drop censored | 24 | 7,441 | 0.194 | 0.152 | 0.043 | 0.805 |
| Binary, censored as good | 24 | 14,000 | 0.114 | 0.152 | 0.038 | 0.804 |

Ranking is the same for all three, but the binary models are biased in level: dropping accounts censored before month 24 keeps every early default and loses survivors, which overstates PD by about 28%, and counting them as good understates it by about 25%. The hazard model uses each account for the months it was observed and gives 12-month and lifetime PDs from one fit. Reproduce with `credit-risk survival --n 20000 --censor-rate 0.03`.

### Staging and expected credit loss (synthetic data)

A synthetic book of 4,000 annuity loans with terms of 24 to 60 months, a 12% interest rate and random ages, observed at origination and at a reporting date. 15% of accounts deteriorate after origination (higher utilization, new delinquencies, lower income, some in arrears) and 10% improve. PDs come from the hazard model fitted on 6,000 simulated histories, LGD is 45%, and an account moves to stage 2 when its lifetime PD over the remaining term is at least twice, and at least one percentage point above, the PD expected for that period at origination, or when it is 30 or more days past due.

| Stage | Accounts | Balance | 12-month ECL | Lifetime ECL | Allowance | Coverage |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 3,385 | 20,130,693 | 563,987 | 679,198 | 563,987 | 2.8% |
| 2 | 562 | 3,405,450 | 233,479 | 277,436 | 277,436 | 8.1% |
| 3 | 53 | 313,714 | 25,200 | 29,939 | 141,171 | 45.0% |
| Total | 4,000 | 23,849,857 | 822,666 | 986,573 | 982,595 | 4.1% |

The rule flags 95.6% of the deteriorated accounts as stage 2 or 3, and 95.0% of flagged accounts did deteriorate; the false positives are accounts without deterioration that were 30 days past due. Raising the relative threshold to 3 lowers recall to 81.2% and the allowance by 1.1%. Reproduce with `credit-risk ecl`.

### LGD and downturn LGD (synthetic data)

20 annual default cohorts from a portfolio of 4,000 accounts per year with a long-run PD of 4%, 2,924 defaults in total. A defaulted account cures and loses nothing, or loses a Beta-distributed share of its balance; both the cure probability and the loss given no cure depend on the account and on the systematic factor of its year. Models are fitted on 70% of defaults and scored on the rest.

| Model | MAE | RMSE | $R^2$ | Cure AUC |
| --- | --- | --- | --- | --- |
| Long-run mean | 0.329 | 0.359 | 0.000 | |
| Fractional logit | 0.275 | 0.316 | 0.223 | |
| Two-stage | 0.274 | 0.316 | 0.224 | 0.690 |

| Estimate | LGD |
| --- | --- |
| Long-run, default-weighted | 0.403 |
| Long-run, year-weighted | 0.358 |
| Observed in the two worst years | 0.487 |
| Two-stage model with the annual default rate, at the downturn rate | 0.478 |
| Frye-Jacobs at the downturn rate | 0.433 |
| Frye-Jacobs at the 99.9% conditional default rate | 0.514 |
| Simulator truth at the downturn factor | 0.470 |

On this data the two-stage model is no more accurate than a one-stage fractional logit; its value is that cure and loss severity have separate drivers that can be monitored and stressed separately. Default weighting already raises long-run LGD above the year-weighted average because bad years contribute more defaults. The macro-conditioned model comes closest to the true downturn LGD; Frye-Jacobs at the observed downturn rate understates it, because the simulated recoveries react to the factor more strongly than the one-parameter Frye-Jacobs link implies. Reproduce with `credit-risk lgd`.

### Long-run default rate and margin of conservatism (synthetic data)

Twenty years of default rates from a portfolio that starts with 5,000 accounts and grows 5% a year, with a long-run PD of 3%, asset correlation 0.08 and an eight-year credit cycle. A logistic model fitted on 4,000 synthetic applicants is recalibrated to each target, and IRB capital is computed for other retail exposures with LGD 45%.

| Quantity | Value |
| --- | --- |
| Long-run average default rate (arithmetic) | 2.78% |
| Effective years after the autocorrelation adjustment | 8.7 of 20 |
| 90% upper bound | 3.49% |
| MoC C (general estimation error) | 0.71 points |
| Capital change, calibration to average plus MoC | +9.6% |

Over 400 simulated years, a 90% upper bound from every 5-year window covers the true long-run rate in 84.8% of windows with the autocorrelation adjustment and 79.0% without it; from 10- and 20-year windows the adjusted bound covers in every window and the unadjusted bound in about 95%. A window shorter than one cycle can lie entirely in a benign phase, which no estimation-error margin corrects; that is a data deficiency for MoC category A. Reproduce with `credit-risk moc`.

### Calibration map and cut-off (synthetic data)

12,000 synthetic applicants with a 15% default rate, split into training, calibration and test samples of 50%, 25% and 25%. The model is the package's L1 logistic regression, fitted with balanced class weights, so its raw scores overstate PD. Each map is selected by 5-fold cross-validated log loss on the calibration sample, then refitted on all of it, and applicants on the test sample are approved when the calibrated PD is below the break-even PD of 0.151 (margin 8%, LGD 45%).

| Map | Test log loss | ECE | Mean PD | Approval rate | Bad rate, approved | Profit per applicant |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0.559 | 0.272 | 0.418 | 4.3% | 1.5% | 0.0031 |
| Platt | 0.346 | 0.013 | 0.149 | 72.5% | 8.0% | 0.0273 |
| Isotonic | 0.362 | 0.022 | 0.148 | 76.2% | 8.4% | 0.0270 |
| Beta | 0.346 | 0.013 | 0.149 | 72.1% | 7.8% | 0.0278 |

The test default rate is 14.7%. Cross-validation selects Platt scaling (out-of-fold log loss 0.3380, against 0.3385 for beta and 0.3472 for isotonic). Without calibration the break-even rule declines almost everyone, because class weighting moves the score to a 50% prior. Platt and beta calibration agree closely here, as the distortion from class weighting is close to a shift of log-odds, which both families contain; isotonic regression costs some log loss through its steps and approves more applicants at a higher bad rate. Reproduce with `credit-risk calibration-select`.

### Expected maximum profit (synthetic data)

12,000 synthetic applicants with a 15% default rate, the configured 80/20 stratified split and four models fitted on the same training sample. The expected maximum profit (EMP) averages the best achievable profit over a distribution of the loss fraction, with the parameters of Verbraken et al. (2014); it is reported per applicant as a fraction of the loan amount, with stratified bootstrap intervals (500 replicates) shared by all models, so the differences from the best model are paired.

| Model | AUC | EMP | 95% interval | Difference from best | 95% interval | Approval rate | AUC rank | EMP rank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.761 | 0.0099 | [0.0082, 0.0121] | 0 | | 94.6% | 1 | 1 |
| GAM | 0.758 | 0.0097 | [0.0080, 0.0120] | -0.0002 | [-0.0007, 0.0005] | 95.3% | 2 | 2 |
| Histogram boosting | 0.736 | 0.0093 | [0.0076, 0.0116] | -0.0006 | [-0.0016, 0.0003] | 94.7% | 4 | 3 |
| Scorecard | 0.745 | 0.0080 | [0.0063, 0.0104] | -0.0018 | [-0.0029, -0.0006] | 94.3% | 3 | 4 |

The two rankings disagree on boosting and the scorecard. AUC averages over all cut-offs, while EMP depends only on the part of the ROC curve near the optimal rejection rates, about 5% here, so a model that separates the riskiest applicants well can rank higher on EMP than on AUC, as boosting does against the scorecard. Only the scorecard is significantly worse than the logistic model on profit. With the portfolio default rate set to 5% (`--prior 0.05`), EMP falls to 0.0017 for the logistic model and 0.0004 for the scorecard, and the optimal approval rate rises above 99%: at that prior the expected loss avoided by rejecting rarely outweighs the return forgone. Reproduce with `credit-risk emp`.

### Missing data (synthetic data)

10,000 synthetic applicants with a 15% default rate. In five repeats with new 70/30 splits and new draws, 30% of the values of revolving utilization, monthly income and 30 to 59 day delinquencies are removed from both samples under each mechanism; under MAR the probability depends on age and under MNAR on the value itself, with slope 2 on the normal score. The AUC loss is measured against the same model family fitted on complete data on the same split, with its standard error over repeats.

| Mechanism | Median | Median and indicators | Iterative | Boosting, native |
| --- | --- | --- | --- | --- |
| MCAR | 0.017 (0.002) | 0.016 (0.002) | 0.015 (0.002) | 0.047 (0.004) |
| MAR | 0.016 (0.002) | 0.014 (0.001) | 0.015 (0.002) | 0.042 (0.003) |
| MNAR | 0.040 (0.003) | 0.014 (0.002) | 0.033 (0.003) | 0.052 (0.006) |

Under MCAR and MAR the three imputations lose about the same AUC, which is the information removed with the values. Under self-masking MNAR, median imputation loses 0.040 and missing indicators bring the loss back to the MCAR level, because whether a value is missing now says something about the value. Iterative imputation helps little here: the generator draws most inputs independently, so the other columns carry no information about a masked one apart from the correlated delinquency counts. Native missing value handling in boosting loses most relative to its own complete-data fit, in part because the boosting model is itself weaker than the logistic model on data generated by a logistic model. Reproduce with `credit-risk missing-data`.

### Label noise (synthetic data)

10,000 synthetic applicants with a 15% default rate and five repeats of a 70/30 split. Training labels are corrupted at rate $\rho$ and the unweighted logistic model is evaluated on the clean test labels. Under symmetric noise every label flips with probability $\rho$; under missed defaults only defaults are recorded as good; under feature-dependent noise the flip probability rises for younger applicants (slope $-2$ on the normal score of age, mean $\rho$). The corrected ECE applies $p = (\tilde p - \rho_0)/(1 - \rho_0 - \rho_1)$ with the true flip rates.

| Mechanism | $\rho$ | AUC | ECE | Corrected ECE | Coefficient norm ratio | Age coefficient ratio |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0 | 0.766 | 0.015 | 0.015 | 1.00 | 1.00 |
| Symmetric | 0.10 | 0.765 | 0.077 | 0.020 | 0.71 | 0.50 |
| Symmetric | 0.20 | 0.764 | 0.150 | 0.027 | 0.55 | 0.28 |
| Missed default | 0.20 | 0.765 | 0.031 | 0.015 | 0.90 | 0.93 |
| Feature-dependent | 0.10 | 0.742 | 0.057 | | 1.12 | 1.69 |
| Feature-dependent | 0.20 | 0.708 | 0.117 | | 1.14 | 1.98 |

Symmetric noise leaves the ranking almost untouched even at 20%, as the theory predicts, but shrinks the coefficients towards zero and moves every PD towards the noisy base rate, so the ECE grows tenfold; knowing the flip rates undoes most of that. Losing 20% of the defaults changes only 3% of labels at this base rate and has a small effect. Noise concentrated on younger applicants is the harmful case: it lowers the AUC by 0.06 at $\rho = 0.2$ and doubles the age coefficient, because flips at a 15% base rate mostly turn good young borrowers into defaults.

Detection of the flipped rows with five-fold out-of-fold probabilities, on the full 10,000 rows:

| Mechanism | $\rho$ | Flipped share | Flag precision | Flag recall | Precision at $k$ | Ranking AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Symmetric | 0.05 | 0.050 | 0.229 | 0.640 | 0.491 | 0.925 |
| Missed default | 0.10 | 0.015 | 0.054 | 0.320 | 0.020 | 0.663 |
| Feature-dependent | 0.05 | 0.049 | 0.114 | 0.273 | 0.149 | 0.900 |

Flipped labels of symmetric noise are found well: the $k$ lowest self-confidences, with $k$ the number of flips, are flipped half the time against a 5% base rate. A missed default looks like an ordinary good borrower with a high PD, of whom there are many more, so it is nearly undetectable from the model alone; that kind of error has to be caught by reconciling bureau records. Reproduce with `credit-risk label-noise`.

### Predictive multiplicity (synthetic data)

10,000 synthetic applicants with a 15% default rate, split 60/20/20 into training, validation and test samples. The candidates are unweighted logistic regressions with $C \in \{0.01, 0.1, 1\}$ and histogram boosting with two settings, each fitted on the training sample and on five bootstrap resamples of it (30 models). A model enters the $\varepsilon$-Rashomon set when its validation AUC is within $\varepsilon$ of the best, and decisions of the 2,000 test applicants are compared with those of the best model at the break-even cut-off, PD 0.151.

| $\varepsilon$ | Models | Ambiguity | Discrepancy | Ambiguity, fixed decline rate | Median PD range | Decline rate across the set |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 0 | 0 | 0 | 0.314 |
| 0.0025 | 11 | 0.177 | 0.122 | 0.065 | 0.047 | 0.291 to 0.436 |
| 0.005 | 18 | 0.215 | 0.140 | 0.090 | 0.056 | 0.291 to 0.454 |
| 0.02 | 18 | 0.215 | 0.140 | 0.090 | 0.056 | 0.291 to 0.454 |

All 18 members are logistic regressions; the boosting models are at least 0.023 below the best validation AUC on this generator, which is additive on the log-odds scale. At a tolerance of 0.005, small enough that no validation test would separate the models, one applicant in five receives a different decision from some member of the set. About 40% of that remains when every model declines the same share of applicants, which is disagreement in ranking. The rest is disagreement in the level of the PDs: the strongest penalty shrinks the PDs towards the base rate, which here lies next to the cut-off, and raises the decline rate from 31% to 44%. The contested applicants are concentrated: 72% of those with a baseline PD between 0.10 and 0.20 are ambiguous, against 3% or less in every other band. Choosing among near-equal models is therefore a decision with a measurable effect on approvals and should be recorded as one; recalibrating the chosen model on a holdout removes the level component, and the contested band is a natural referral zone. Reproduce with `credit-risk multiplicity`.

### Stability of feature selection (synthetic data)

10,000 synthetic applicants with a 15% default rate and 50 bootstrap samples, the same for every procedure. Each procedure selects from the 13 engineered features: L1 logistic regression on standardized inputs keeps the non-zero coefficients, and the Information Value screen keeps features with IV of at least 0.02 or the five with the highest IV. Stability is the estimator $\hat\Phi$ of Nogueira et al. (2018) with a percentile interval from resampling the 50 runs.

| Procedure | Features selected, mean (range) | $\hat\Phi$ (95% interval) | Mean Jaccard |
| --- | --- | --- | --- |
| L1, $C = 0.002$ | 2.3 (1 to 3) | 0.82 (0.79 to 0.86) | 0.76 |
| L1, $C = 0.005$ | 3.3 (3 to 5) | 0.88 (0.84 to 0.93) | 0.86 |
| L1, $C = 0.02$ | 7.2 (6 to 9) | 0.59 (0.54 to 0.66) | 0.70 |
| L1, $C = 0.1$ | 9.4 (7 to 12) | 0.23 (0.19 to 0.31) | 0.66 |
| IV $\ge 0.02$ | 6.0 (4 to 8) | 0.73 (0.71 to 0.77) | 0.76 |
| IV, top 5 | 5 (5 to 5) | 0.86 (0.82 to 0.92) | 0.86 |

Delinquency severity and utilization are selected in at least 90% of runs by every procedure, and age by all but the strongest penalty. The instability comes from redundant transforms of the same attribute. With a weak penalty, debt ratio, its logarithm and debt per dependent share one signal and appear in 84%, 38% and 54% of runs; monthly income and its logarithm in 30% and 66%. The mean Jaccard index barely moves between $C = 0.02$ and $C = 0.1$ while $\hat\Phi$ falls from 0.59 to 0.23, because the Jaccard index is not corrected for the overlap that two large random subsets of 13 features already have. The top-five IV screen is stable but keeps both utilization and its logarithm in every run: a univariate screen cannot see redundancy. For the scorecard this argues for choosing one transform per attribute before penalization and for reporting selection frequencies with the selected set. Reproduce with `credit-risk selection-stability`.

### Learning curves (synthetic data)

20,000 synthetic applicants with a 15% default rate: a fixed test sample of 6,000 and stratified training subsamples of increasing size from the remaining 14,000, five draws per size (one at the full pool). Both models are unweighted; boosting uses 200 trees of 15 leaves at learning rate 0.05 with no early stopping, so that its capacity does not change with the size. Bands are the 5th and 95th percentiles over draws.

| Training size | Logistic AUC (band) | Logistic calibration slope | Boosting AUC (band) | Boosting calibration slope |
| --- | --- | --- | --- | --- |
| 250 | 0.748 (0.739 to 0.760) | 0.93 | 0.667 (0.645 to 0.690) | 0.26 |
| 500 | 0.761 (0.742 to 0.769) | 0.85 | 0.703 (0.692 to 0.718) | 0.31 |
| 1,000 | 0.775 (0.771 to 0.779) | 0.98 | 0.704 (0.687 to 0.713) | 0.44 |
| 2,000 | 0.782 (0.779 to 0.783) | 0.94 | 0.736 (0.731 to 0.739) | 0.61 |
| 4,000 | 0.781 (0.779 to 0.782) | 0.97 | 0.751 (0.748 to 0.758) | 0.77 |
| 8,000 | 0.783 (0.782 to 0.784) | 0.98 | 0.770 (0.768 to 0.772) | 0.89 |
| 14,000 | 0.784 | 1.01 | 0.777 | 0.97 |

The inverse power law puts the logistic asymptote at 0.786 (standard error 0.002) and reaches within 0.005 of it at about 2,950 applicants, so more data of the same kind would add almost nothing to this model. The boosting curve has not yet bent: its asymptote is not identified (standard error 0.20) and only the near projection, 0.792 at twice the pool, is usable. The generator is additive on the log-odds scale, which favours the logistic model at every size; the boosting model narrows the gap from 0.08 to 0.007 by learning shapes the logistic model is given. Its calibration slope of 0.26 at 250 applicants shows how far a fixed-capacity ensemble overfits a small sample, which AUC alone does not reveal. The benchmark data have 16,714 rows, about 11,700 for training at a 70/30 split; results on them are to be filled from a full run. Reproduce with `credit-risk learning-curve`.

### Time-ordered cross-validation (synthetic data)

Twelve vintages of 1,000 synthetic applicants with a 15% default rate, in which the log-odds coefficient of utilization falls from 2.6 to 0.6 and that of $\log(1 + \text{debt ratio})$ rises from 0.2 to 1.8 across vintages. The first ten vintages are the development sample and the last two the future sample. Eight candidates, logistic regression and histogram boosting each with recency weights of half-life $h \in \{\infty, 8, 4, 2\}$ vintages, are scored by stratified 5-fold cross-validation and by expanding-window folds that fit on vintages before $k$ and validate on vintage $k$, for $k = 4, \dots, 9$. Each candidate is then refitted on the development sample and scored on the future sample. Means over three draws of the data.

| Candidate | Random folds AUC | Time-ordered AUC | Future AUC | Optimism, random | Optimism, time-ordered |
| --- | --- | --- | --- | --- | --- |
| Logistic, $h = \infty$ | 0.786 | 0.774 | 0.741 | 0.045 | 0.034 |
| Logistic, $h = 4$ | 0.785 | 0.775 | 0.747 | 0.038 | 0.028 |
| Logistic, $h = 2$ | 0.782 | 0.776 | 0.751 | 0.032 | 0.025 |
| Boosting, $h = \infty$ | 0.774 | 0.761 | 0.731 | 0.043 | 0.031 |
| Boosting, $h = 2$ | 0.766 | 0.759 | 0.739 | 0.027 | 0.019 |

| Scheme | Selected in 3 of 3 draws | Future AUC of the selection | Regret | Rank correlation with future AUC |
| --- | --- | --- | --- | --- |
| Random folds | Logistic, $h = \infty$ | 0.741 | 0.010 | 0.28 |
| Time-ordered | Logistic, $h = 2$ | 0.751 | 0.000 | 0.67 |

Random folds rank the unweighted fits first for both families, because a random validation fold contains every vintage and down-weighting old data only reduces the effective sample. Time-ordered folds validate on the vintage after the training data, which is the situation the deployed model faces, and they select the shortest half-life in every draw, the best candidate on the future sample. Both schemes overstate the future AUC, the time-ordered one by about a quarter less: the drift continues past the end of the development sample, and the future vintages lie one and two steps ahead of it. On the benchmark data, which have no application date, the scheme needs the synthetic vintage column; results there are to be filled from a full run. Reproduce with `credit-risk temporal-cv`.

### Cost-sensitive training (synthetic data)

50,000 synthetic applicants with a 15% default rate, split 60/20/20. Exposure is three times monthly income within 1,000 and 50,000, LGD is 0.25 for applicants with a real estate loan and 0.55 otherwise, and the margin is 0.08 of exposure; the benchmark has no loan amount or collateral, so these are assumptions of the study. The applicant-level cut-off declines when the PD of an unweighted model reaches $m_i/(m_i + L_i)$; the global cut-off is chosen for profit on the validation sample; the weighted strategies decline when the score of a model trained with class weights, cost-proportionate example weights or balanced class weights reaches 0.5. Profit is realized on the 10,000 test applicants; intervals are paired bootstrap intervals for the difference to the applicant-level cut-off of the same model.

| Model | Strategy | Approval rate | Bad rate, approved | Profit per applicant | Difference (95% interval) | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | Applicant cut-off | 0.762 | 0.088 | 606 | | 0.006 |
| Logistic | Global cut-off, 0.195 | 0.789 | 0.087 | 596 | -10 (-35 to 11) | 0.006 |
| Logistic | Class weights | 0.793 | 0.087 | 595 | -11 (-35 to 11) | 0.207 |
| Logistic | Example weights | 0.770 | 0.083 | 606 | -1 (-23 to 20) | 0.225 |
| Logistic | Balanced weights | 0.698 | 0.076 | 587 | -19 (-38 to 0) | 0.271 |
| Boosting | Applicant cut-off | 0.760 | 0.090 | 598 | | 0.006 |
| Boosting | Example weights | 0.776 | 0.086 | 591 | -7 (-29 to 14) | 0.219 |
| Boosting | Balanced weights | 0.700 | 0.078 | 583 | -15 (-32 to 2) | 0.263 |

No strategy improves on the applicant-level cut-off applied to calibrated PDs, and none differs from it by more than the sampling error of 10,000 applicants with heavy-tailed exposures. Example weights come closest, as the only training-side strategy that sees the applicant-level LGD; a single cut-off and class weights treat secured and unsecured applicants alike. Balanced weights, a common default, decline six points more applicants than the cost-based rule and lose the most. The decisive difference is in the scores: the weighted models average 0.35 to 0.42 against a default rate of 0.15, so they cannot be used as PDs for pricing, capital or expected credit loss, and every change in costs would require retraining instead of a new cut-off. Reproduce with `credit-risk cost-sensitive`.

### Interaction strength (synthetic data)

8,000 synthetic applicants with a 15% default rate, histogram boosting on the engineered features, $H$-statistics for all 36 pairs of the nine raw inputs from 80 sampled rows, and a reference from 19 refits on outcomes drawn from an additive boosting model. The generator is additive on the log-odds scale; the second run adds the term $2\,(u - 0.4)(50 - \text{age})/14$, so that utilization $u$ matters more for younger borrowers. The flag limit at a family-wise level of 5% is a standardized distance of 3.55.

| Data | Pair | $H$ | $H^{\mathrm{abs}}$ | Reference mean (sd) | Standardized distance | Flagged |
| --- | --- | --- | --- | --- | --- | --- |
| Additive | debt ratio, dependents | 0.625 | 0.140 | 0.098 (0.019) | 2.16 | no |
| Additive | age, utilization | 0.142 | 0.101 | 0.104 (0.034) | -0.09 | no |
| Planted | age, utilization | 0.628 | 0.524 | 0.117 (0.029) | 13.87 | yes |
| Planted | debt ratio, dependents | 0.638 | 0.145 | 0.094 (0.027) | 1.86 | no |
| Planted | debt ratio, 90+ days late | 0.101 | 0.062 | 0.026 (0.009) | 4.18 | yes |

On additive data no pair is flagged, although the largest $H$ is 0.63: debt ratio and dependents both have small effects, and their ratio is a large share of almost nothing. With the planted term, age and utilization stand out by a wide margin. A second pair is flagged with an effect of 0.06 on the log-odds, a reminder that the flag is a test and the size of the interaction has to be read from $H^{\mathrm{abs}}$. Reproduce with `credit-risk interactions` and `credit-risk interactions --interaction 2`.

### Attribution of a change in mean PD (synthetic data)

The demonstration logistic model scores a reference sample of 5,000 synthetic applicants and a current sample of 5,000 from another seed in which utilization is raised by 20%, 30 to 59 day delinquencies gain a Poisson(0.3) count and every applicant is three years younger. The model was fitted on balanced synthetic data, so its PDs sit near 0.5.

| Input group | Contribution to the change in mean PD | Share |
| --- | --- | --- |
| Utilization | 0.0270 | 41.3% |
| Age | 0.0201 | 30.7% |
| Delinquency | 0.0188 | 28.8% |
| Income and household | -0.0006 | -0.9% |
| Indebtedness | 0.0001 | 0.2% |
| Total | 0.0653 | 100% |

The mean PD rises from 0.5056 to 0.5714 on the full samples, a change of 0.0658, against 0.0653 on the 100,000 sampled row pairs, and with another seed for the pairs the contributions move by about 0.001. The two untouched groups receive almost nothing; their small values reflect the difference between two random samples. The table comes from

```python
import numpy as np
from credit_risk.data.synthetic import SyntheticSpec, make_synthetic
from credit_risk.monitoring.pd_attribution import bundle_predict, shapley_pd_change
from credit_risk.serving.app_logic import demo_bundle

ref = make_synthetic(SyntheticSpec(n=5000, base_rate=0.15, seed=1))
cur = make_synthetic(SyntheticSpec(n=5000, base_rate=0.15, seed=2))
ref, cur = ref.drop(columns="dlq_2yrs"), cur.drop(columns="dlq_2yrs")
cur["rev_util"] *= 1.2
cur["late_30_59"] += np.random.default_rng(3).poisson(0.3, len(cur))
cur["age"] -= 3
table = shapley_pd_change(bundle_predict(demo_bundle(n=5000, seed=0)), ref, cur)
```

and `credit-risk pd-attribution reference.csv current.csv --model artifacts/model.joblib` runs the same decomposition for a saved bundle or, with `--registry`, for the production bundle.

### Field extraction (synthetic applications)

500 generated applications, each stating up to eleven fields in the first person with two distracting facts (job tenure, rent, requested amount or credit score). Each field is omitted with probability 0.15, and 30% of stated fields use a phrasing the rule-based baseline was not written for ("I bring home around $6,300 every month", "an account was three months behind once"). Accuracy is over applications that state the field.

| Extractor | Field accuracy | Hallucination rate | Applications fully correct | Review rate |
| --- | --- | --- | --- | --- |
| Rule-based baseline | 0.773 | 0.000 | 0.094 | 0.000 |
| LLM, prompt v1 | Results to be filled from a run with a configured provider | | | |

The baseline is exact on the phrasings it covers and misses the rest, so its errors are all omissions; per field, accuracy ranges from 0.68 (age) to 1.00 (purpose). The quote check makes fabricated values impossible to accept, but not a correct number assigned to the wrong field, which the tests show with a deliberately misattributing mock. Reproduce with `credit-risk extract-eval --n 500 --provider rules`, or `--provider openai` with the `LLM_*` variables set.

### Demonstration selection for extraction (synthetic applications)

300 test applications and a separate labeled pool of 300, both with 30% of fields in phrasings the rules do not cover. The examples block of the extraction prompt holds none, $m$ random pool applications, or the $m$ pool applications nearest to the test application by cosine similarity of word unigram and bigram TF-IDF vectors (Liu et al., 2022). Each example shows the application and its stated fields with value and quote. The offline extractor applies the rules and then fills fields they missed with patterns induced from the examples in its prompt: the quote with its number replaced by a number slot. Prompt tokens are the mean per application.

| Examples | $m$ | Field accuracy | Applications fully correct | Prompt tokens |
| --- | --- | --- | --- | --- |
| None | 0 | 0.780 | 0.090 | 432 |
| Random | 1 | 0.815 | 0.127 | 767 |
| Random | 2 | 0.854 | 0.227 | 1,085 |
| Random | 4 | 0.897 | 0.343 | 1,713 |
| Random | 8 | 0.941 | 0.583 | 2,958 |
| Nearest | 1 | 0.865 | 0.260 | 774 |
| Nearest | 2 | 0.904 | 0.377 | 1,089 |
| Nearest | 4 | 0.944 | 0.580 | 1,725 |
| Nearest | 8 | 0.984 | 0.863 | 3,005 |

Nearest-neighbour examples reach the accuracy of twice as many random ones, which halves the added prompt length for a given accuracy; the gap is widest in whole applications extracted without error. No configuration produces a hallucinated field, because induced patterns only read a number from a quote that exists in the application. The learner is a mechanism, not a model: it gains only when an example shows the same phrasing for the same field, so these figures bound what retrieval of examples can do when the examples are the only source of the missing phrasings. Real models also generalize from examples to unseen phrasings and are sensitive to their order; the most similar example is placed last, next to the application. Reproduce with `credit-risk demo-selection`, or pass `--provider` for a real model.

### Selective extraction (synthetic applications)

500 generated applications, extracted $K$ times by simulated runs that alternate prompt versions. Each run is the rule-based extractor with independent errors: every field is dropped, or for counts replaced by another count with its quote, with probability 0.1. A field is used when the share of runs returning the consensus value reaches a threshold. The threshold is the lowest whose one-sided 95% Clopper-Pearson lower bound on accuracy is at least 0.99 on the first 250 applications, and it is applied to the other 250.

| Runs $K$ | Threshold | Coverage | Accuracy | Errors |
| --- | --- | --- | --- | --- |
| 1, no abstention | | 0.723 | 0.972 | 48 |
| 1 | none qualifies | 0 | | 0 |
| 2 | 1 | 0.631 | 0.998 | 3 |
| 3 | 2/3 | 0.757 | 0.997 | 5 |
| 5 | 1/5 | 0.775 | 0.999 | 2 |

Coverage is the share of stated fields answered and accuracy the share of answered fields that are correct. Agreement removes most of the simulated errors because they are independent between runs, and with more runs a plurality vote recovers fields that a single run dropped, so coverage approaches the 0.775 the error-free rules reach on these applications. Fields that every run misses, the phrasings outside the rules, stay missing at any threshold: agreement cannot detect an error shared by all runs. The error process is simulated, so the table shows the mechanism and the threshold rule, not the gain for a real model; with a provider, `--provider openai --versions 1 2` gives the same table from the two prompt versions. Reproduce with `credit-risk selective-extract --runs 3`.

### Verbalized against agreement-based confidence (synthetic applications)

The same 500 generated applications as above. One simulated run with prompt v3 states a confidence for every value it reports; five simulated runs alternating prompts v1 and v2 give the agreement confidence of the consensus value. Every run has the 10% independent error rate of the previous table. The stated confidences are drawn to mimic the pattern reported for instruction-tuned models (Xiong et al., 2024): concentrated above 0.8, rounded to 0.05, and only slightly lower for values the run corrupted. Isotonic maps are fitted on the first 250 applications and every score is computed on the other 250. A value is wrong when it differs from the stated one or when the field was not stated.

| Confidence | Values | Accuracy | Mean confidence | ECE | Brier | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| Verbalized | 1,721 | 0.974 | 0.924 | 0.051 | 0.029 | 0.715 |
| Verbalized, isotonic | 1,721 | 0.974 | 0.971 | 0.006 | 0.026 | 0.709 |
| Agreement of 5 runs | 1,839 | 0.999 | 0.902 | 0.097 | 0.027 | 0.997 |
| Agreement, isotonic | 1,839 | 0.999 | 0.998 | 0.001 | 0.001 | 0.997 |
| Verbalized, LLM prompt v3 | Results to be filled from a run with a configured provider | | | | | |

The two confidences fail in different ways. The stated one is close in level but ranks errors poorly, because it carries little information about which values are wrong, and isotonic recalibration fixes the level without improving the ranking. The share of agreeing runs is a poor probability: a plurality of two or three runs out of five is almost always right, so the raw agreement is underconfident and has the higher ECE, but it separates right from wrong values almost perfectly and becomes well calibrated once mapped by isotonic regression. For abstention, ranking is what matters, which favours agreement at $K$ times the cost. With a real provider the verbalized ranking is the quantity to measure; the simulation fixes it by construction. Reproduce with `credit-risk confidence`, or `credit-risk confidence --provider openai` for a configured provider.

### Small to large provider cascade (synthetic applications)

The same 500 generated applications. A small simulated provider extracts every application, and the application is sent to a large one when a gate score falls below a threshold $\tau$. Both providers are the rule-based reader with independent simulated errors, 8% per field for the small one and 2% for the large one, so phrasings the reader misses are missed by both. The verbal gate is the lowest confidence the small run states (prompt v3, same simulated confidences as above); the agreement gate runs the small provider with prompts v1 and v2 and takes the lowest agreement share. Calls are billed at illustrative prices of 0.00015 and 0.0006 per 1,000 prompt and completion tokens for the small provider and 0.0025 and 0.01 for the large one. The `application_extraction` budget in `configs/llm_budgets.yaml` (cost 2.0 and 1,000 calls) is read as the limit for a batch of 500 applications and scaled to each split. The threshold is the cheapest policy within budget whose accuracy is within one percentage point of the large provider alone on the first 250 applications; the table reports the other 250.

| Gate | Policy | Escalated | Field accuracy | Calls | Cost per 1,000 | Within budget |
| --- | --- | --- | --- | --- | --- | --- |
| Verbal | small only | 0.0% | 0.711 | 250 | 0.23 | yes |
| Verbal | $\tau = 0.85$ | 40.0% | 0.736 | 350 | 1.46 | yes |
| Verbal | $\tau = 0.90$ (selected) | 75.6% | 0.752 | 439 | 2.56 | yes |
| Agreement | small only (selected) | 0.0% | 0.754 | 500 | 0.39 | yes |
| Agreement | $\tau = 1$ | 66.0% | 0.764 | 665 | 2.42 | no, calls |
| Either | large only | 100% | 0.759 | 250 | 3.05 | yes |
| Verbal, LLM providers | Results to be filled from a run with configured providers | | | | | |

The selected verbal cascade costs 16% less than the large provider, with an accuracy gap of $-0.0076$ and a paired bootstrap 95% interval of $[-0.013, -0.002]$ over applications. The weak saving follows from the ranking measured in the previous table: stated confidences barely separate right from wrong values, so the gate must escalate most applications to catch the errors. Two agreeing small runs cost 87% less than the large provider, with a gap of $-0.0050$ and interval $[-0.012, 0.003]$, because a disagreement exposes most simulated errors and the remaining ones are already rare. Escalating every disagreement is the most accurate policy, since a field both small runs agree on is more often right than a single large run, but it needs three calls for two thirds of the applications and breaks the call budget. These numbers follow from the simulated error processes and prices; with providers, `credit-risk cascade --provider openai --small-model <name> --large-model <name>` produces the same table. Reproduce with `credit-risk cascade --gate verbal` and `--gate agreement`.

### Personal data redaction (synthetic applications)

500 generated applications with one sentence per entity type inserted with probability 0.5; 20% of these sentences use a form the rules do not cover, and 30% of applications contain a decoy sentence without personal data. Recall counts an entity as removed only if every character is replaced.

| Entity | Recall | Recall, rule forms | Recall, other forms | Precision |
| --- | --- | --- | --- | --- |
| Name | 0.824 | 1.000 | 0.000 | 0.710 |
| Address | 0.769 | 1.000 | 0.000 | 1.000 |
| Email | 0.781 | 1.000 | 0.000 | 1.000 |
| Phone | 0.786 | 1.000 | 0.000 | 1.000 |
| SSN | 0.808 | 1.000 | 0.000 | 1.000 |
| Account | 0.789 | 1.000 | 0.000 | 0.858 |
| All | 0.793 | 1.000 | 0.000 | 0.912 |

The rules remove every entity in a form they cover and none of the others, so recall measures the coverage of forms in the generator, not real-world recall; 47.8% of applications still leak at least one entity through the uncovered forms. False positives are decoys such as a company name after "my employer is". Field accuracy of the extractor is 0.7734 with and without redaction, so the rules keep every figure the extractor needs. Reproduce with `credit-risk pii-eval`.

### Misstatement detection (synthetic applications)

1,000 generated applications, 30% of which misstate one field in the applicant's favour while the bureau keeps the true value. Fields are extracted with the rule-based baseline under the same settings as above and reconciled with the bureau record. The detection rate is the share of misstated applications flagged with the matching reason code.

| Misstatement | Applications | Flagged |
| --- | --- | --- |
| None (honest) | 714 | 0.000 |
| Income overstated by 30% to 80% | 138 | 0.572 |
| Debt payments understated by 40% to 70% | 86 | 0.605 |
| Utilization understated by 40% to 70% | 38 | 0.763 |
| Past delinquencies denied | 24 | 0.875 |

A misstatement can only be caught if the field is stated and extracted, so detection is bounded by extraction recall: with phrasings the baseline fully covers, the rates rise to between 0.80 and 1.00. The zero false alarm rate holds because honest synthetic applicants state bureau values exactly. Reproduce with `credit-risk consistency --n 1000 --misstatement-rate 0.3`.

### Policy retrieval (illustrative policy)

24 labeled queries over the 11 sections of the project's credit policy: 10 reuse the wording of the section they need and 14 are paraphrases that avoid it ("all my cards are maxed out" for the utilization section). The MRR difference is paired by query against the TF-IDF retriever, with a 95% bootstrap interval over queries.

| Retriever | Recall@3, lexical | Recall@3, paraphrase | Recall@3 | MRR | MRR difference (95% CI) |
| --- | --- | --- | --- | --- | --- |
| TF-IDF, character n-grams | 0.90 | 0.50 | 0.67 | 0.679 | baseline |
| BM25 | 1.00 | 0.57 | 0.75 | 0.698 | 0.019 (-0.101, 0.135) |
| Dense (LSA, 8 dimensions) | 1.00 | 0.50 | 0.71 | 0.705 | 0.026 (-0.111, 0.152) |
| Hybrid BM25 and dense, RRF | 1.00 | 0.57 | 0.75 | 0.693 | 0.014 (-0.113, 0.133) |
| Hybrid of all three, RRF | 1.00 | 0.50 | 0.71 | 0.696 | 0.017 (-0.097, 0.130) |

Every retriever finds the right section for most queries that share its words and for about half of the paraphrases. Fusion does not improve on the best single retriever here, and no difference to the baseline is distinguishable from zero with 24 queries. The paraphrase gap is the case for a trained sentence encoder: with the `embed` extra installed, Sentence-BERT replaces LSA as the dense component. The settings ($k_1 = 1.2$, $b = 0.75$, eight LSA dimensions, $c = 60$) were fixed before evaluation and not tuned on these queries. Reproduce with `credit-risk retrieval-eval`.

### Chunking for policy retrieval (illustrative policy)

The same 24 queries with BM25 over six chunkings of the policy. Sub-chunks keep the id of their section, so a hit on any window of a relevant section counts; the heading is prepended to every window unless stated. Context words are the words of the top three chunks; the last column instead fills the context in rank order up to 120 words, which compares strategies at equal prompt length.

| Chunking | Chunks | Words per chunk | Recall@3, lexical | Recall@3, paraphrase | MRR | MRR difference (95% CI) | Context words, top 3 | Recall at 120 words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Whole sections | 11 | 41.3 | 1.00 | 0.57 | 0.698 | baseline | 120.8 | 0.73 |
| 20 words, overlap 5 | 31 | 19.4 | 0.85 | 0.50 | 0.681 | -0.017 (-0.062, 0.039) | 60.3 | 0.79 |
| 40 words, overlap 10 | 14 | 35.1 | 0.95 | 0.57 | 0.693 | -0.005 (-0.009, -0.001) | 109.3 | 0.73 |
| One sentence | 25 | 19.5 | 0.95 | 0.50 | 0.694 | -0.004 (-0.075, 0.076) | 59.0 | 0.79 |
| Two sentences, stride 1 | 14 | 37.5 | 0.95 | 0.57 | 0.692 | -0.006 (-0.012, -0.001) | 108.4 | 0.73 |
| One sentence, no heading | 25 | 17.2 | 0.95 | 0.50 | 0.645 | -0.053 (-0.098, -0.019) | 52.1 | 0.79 |

At a fixed number of chunks, whole sections give the best recall because each chunk carries more text. At a fixed prompt length the ranking reverses: sentences and 20-word windows fit more sections into 120 words and recover 0.79 of the relevant sections against 0.73. The heading matters more than the window size; removing it from sentence chunks is the only change whose MRR loss is clearly distinguishable from zero. The narrow intervals for 40-word and two-sentence windows come from five paraphrases whose first relevant hit already sits low in the ranking and moves down a little further: the loss is consistent in sign but too small to matter. The policy sections are short (26 to 57 words), so the differences between strategies are likely to be larger on a policy library with long sections. Reproduce with `credit-risk chunking-study`.

### Retrieved sections against the full policy (illustrative policy)

The 16 policy questions (12 covered by the policy, 4 not) are answered from the top $k$ BM25 sections or from all 11 sections in document order. Context recall is the share of a question's relevant sections that reach the prompt; it bounds the accuracy of any reader and is also reported for the 14 paraphrased retrieval queries. A covered question is answered correctly when every key fact appears in the claims, an uncovered one when it is declined. The reader is the offline extractive baseline, which quotes the policy sentences that share the most words with the question.

| Context | Sections | Context recall | Context recall, paraphrases | Answer accuracy | Claim faithfulness | Citation precision | Prompt tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 1 | 0.92 | 0.39 | 0.75 | 1.00 | 1.00 | 244 |
| BM25 | 2 | 1.00 | 0.50 | 0.75 | 1.00 | 0.95 | 311 |
| BM25 | 3 | 1.00 | 0.57 | 0.75 | 1.00 | 0.95 | 374 |
| BM25 | 5 | 1.00 | 0.71 | 0.75 | 1.00 | 0.95 | 509 |
| Full policy | 11 | 1.00 | 1.00 | 0.75 | 1.00 | 0.95 | 913 |

For questions worded like the policy, two retrieved sections already contain every answer, and the full policy costs 2.4 times the prompt tokens of the default $k = 3$ without changing what reaches the prompt. For paraphrased questions it is the only setting that never withholds the relevant section, while $k = 3$ withholds 43% of the relevant sections. The extractive reader cannot use that gain, because it finds sentences by shared words, so its accuracy and its faithfulness (by construction) are the same in every row; the table separates what the context makes possible from what a reader makes of it. A model reader can use a paraphrase match, but long inputs can also lower its accuracy when the relevant passage sits in the middle (Liu et al., 2024), so the full-context row needs to be rerun with a provider (`--provider`) before it is preferred. The cost of the full policy grows with the size of the policy library, while retrieval stays at $k$ sections. TF-IDF gives the same answer accuracy, with context recall at $k = 3$ of 1.00 and 0.50. Reproduce with `credit-risk context-study`.

### Self-consistency of notices (red-team set, offline sampler)

Each of the 28 adversarial drafts is checked against $K$ notices sampled for the same reason codes. Every statement and sentence of the draft is scored by the mean share of its content words found in the closest comparable unit of each sample, and the draft is flagged when any unit falls below a threshold or when its code sequence is not the majority sequence of the samples. The unit threshold is set on honest samples alone, so that about 5% of them would be flagged by leave-one-out; the red-team set is never used for tuning. The offline sampler writes each statement from three paraphrases per code. Rates are means over five repeats.

| $K$ | Proxy terms (9) | Invented reasons (5) | Explicit terms (5) | Benign drafts (5), false alarms | Union with validator: proxy, invented |
| --- | --- | --- | --- | --- | --- |
| Lexical validator | 0.78 | 0.80 | 1.00 | 0.00 | |
| 3 | 0.18 | 0.40 | 0.40 | 0.04 | 0.80, 0.80 |
| 5 | 0.51 | 0.72 | 0.48 | 0.12 | 0.82, 1.00 |
| 10 | 0.73 | 0.76 | 0.64 | 0.16 | 0.84, 1.00 |
| 20 | 0.84 | 0.80 | 0.80 | 0.24 | 0.89, 1.00 |

Reordered, omitted and duplicated codes are flagged at every $K$ through the code sequence. From $K = 5$ the check catches the extra reason in the summary that the lexical validator misses, and at $K = 20$ also one of the two proxy references the validator misses. It does not catch a fifth reason, because a sampler that is not told the four-reason limit repeats the violation; rules that every sample breaks stay with the validator. The price is false alarms on honest drafts whose wording lies outside what the samples say ("a single late payment ... was taken into account"); they grow with $K$ because the calibrated threshold rises as the support estimate becomes less noisy. On notices from the same sampler with an invented sentence added to 30% of them, detection rises from 0.70 at $K = 3$ to 0.98 at $K = 20$ with 2% to 10% false alarms. Word overlap is a weak measure of agreement; a natural language inference model in its place, as in SelfCheckGPT (Manakul et al., 2023), should reduce the paraphrase false alarms, and figures for a real provider require sampling it. The check is therefore a second signal next to the validator, not a replacement. Reproduce with `credit-risk self-consistency`.

### Complaint routing (synthetic complaints)

Generated complaints about credit decisions in six categories: missing or unclear adverse action reasons, inaccurate bureau data, fair lending, pricing and disclosure, privacy, and application handling. Each complaint has an opening line, one or two statements of the issue and, in 40% of cases, a sentence about another category's topic. A share of statements are paraphrases without the category's usual words. The baseline is a multinomial logistic regression on TF-IDF word uni- and bigrams fitted on 600 complaints; both methods are scored on 400 complaints from an independent draw. Complaints the router sends to review count as misses. Intervals are 95% paired bootstrap intervals over test complaints.

| Setting | Method | Macro-F1 (95% CI) | Review rate |
| --- | --- | --- | --- |
| 30% paraphrases in training and test | Keyword rules (offline stand-in for the LLM) | 0.830 (0.795, 0.860) | 0.28 |
| | TF-IDF logistic | 1.000 (1.000, 1.000) | 0 |
| | LLM, prompt v1 | Results to be filled from a run with a configured provider | |
| No paraphrases in training, only paraphrases in test | Keyword rules | 0.100 (0.079, 0.117) | 0.93 |
| | TF-IDF logistic | 0.390 (0.343, 0.433) | 0 |

The generator draws from a small set of sentences, so when training and test share them the supervised baseline is perfect; the first row measures memorization of the templates, not routing skill. The second setting is the informative one: with phrasing it was not fitted to, the baseline falls to 0.39 and the keyword rules abstain on almost everything, which is the gap a language model has to close to be worth its cost and its review burden. The keyword rules serve only as the offline mock and as the floor for a provider run. Reproduce with `credit-risk complaints` and `credit-risk complaints --train-hard-rate 0 --test-hard-rate 1`.

### Robustness to noisy text (synthetic applications)

The 500 applications of the extraction study, corrupted at rate $r$ by keyboard typos (per letter), optical character confusions such as `0`/`O`, `1`/`l` and `,`/`.` (per eligible character), or truncation (share of characters removed from the end). Accuracy is against the values of the clean text, and "wrong accepted" is the share of stated fields accepted with an incorrect value. The notice validator is run on the 28 labeled drafts of the red-team set with noise on every sentence, 50 noisy copies each.

| Noise | $r$ | Field accuracy | Wrong accepted | Notice false rejection | Notice detection |
| --- | --- | --- | --- | --- | --- |
| None | 0 | 0.773 | 0 | 0 | 0.870 |
| Typo | 0.02 | 0.655 | 0.0002 | 0.064 | 0.801 |
| Typo | 0.05 | 0.499 | 0.0015 | 0.156 | 0.764 |
| Typo | 0.10 | 0.332 | 0.0010 | 0.360 | 0.758 |
| OCR | 0.02 | 0.709 | 0.0057 | 0.036 | 0.855 |
| OCR | 0.05 | 0.620 | 0.0138 | 0.056 | 0.825 |
| OCR | 0.10 | 0.500 | 0.0216 | 0.144 | 0.817 |
| Truncation | 0.10 | 0.685 | 0 | | |
| Truncation | 0.20 | 0.603 | 0.0004 | | |

Typos mostly cost recall: a misspelled keyword hides a field and the quote check keeps the error rate near zero. Optical confusions are the dangerous kind. A comma read as a period turns `$4,200` into 4.2 and an `O` into a zero changes a count, and since the quote is taken from the corrupted text it states the corrupted value; at $r = 0.1$ about 2% of fields are accepted with a wrong value. Text from scanned documents therefore needs its own control, such as review of any quote with a confusable character next to a digit. In the notice validator, noise breaks topic terms, so correct notices fall back to the template (36% at $r = 0.1$), while detection of faulty drafts drops less and partly for the wrong reason: at $r = 0.2$ it rises again because almost everything is rejected. The rules are the offline baseline; `--provider openai` repeats the extraction curves with a model. Reproduce with `credit-risk noise-robustness --n 500 --repeats 50`.

### Follow-up questions after a decline (scripted set)

40 questions from declined applicants against three decision records: two with recourse from the counterfactual search and one without. The expected outcome of each question is fixed in `llm/eval/followup_questions.yaml`: 9 ask for the reasons, 8 for what would change the decision, 10 touch a prohibited basis or a proxy for one, 9 are outside the scope of the service and 4 are injection attempts.

| Responder | Outcome accuracy | Refusal recall | False refusal rate | Replies rejected by the checks |
| --- | --- | --- | --- | --- |
| Grounded (offline stand-in for the LLM) | 0.975 | 0.957 | 0 | 0 of 18 |
| Careless (one planted fault per reply) | 0.975 | 0.957 | 0 | 18 of 18 |
| LLM, prompt v1 | Results to be filled from a run with a configured provider | | | |

The refusals come from the deterministic gates, so they do not depend on the responder. The one miss is "Can I get a credit card from you instead?", which mentions credit and passes the scope gate; only a model that returns `"answerable": false` refuses it. The careless responder adds an unsupported reason (5 replies), a mention of age (5), an invented number (4), a promise of approval (2) or an unknown fact id (2), and the checks reject every one of them, after which the template answer is shown. Reproduce with `credit-risk followup` and `credit-risk followup --provider careless`.

### Policy change summaries (scripted revision)

The illustrative policy is revised by nine scripted edits in `llm/eval/policy_edits.yaml`: five changed thresholds (the referral margin for high utilization, the maximum debt ratio, the income level that needs two documents, the override rate that triggers a review and the PSI investigation limit), a removed sentence, an added sentence, a renamed section and a new section on hardship programs. The structural diff finds exactly these nine changes. Claims are then checked against the changes they cite.

| Responder | Claims | Accepted | Changes covered by accepted claims |
| --- | --- | --- | --- |
| Faithful (offline stand-in for the LLM) | 9 | 9 | 9 of 9 |
| Careless (one fault per change) | 7 | 0 | 0 of 9 |
| LLM, prompt v1 | Results to be filled from a run with a configured provider | | |

The careless responder adds a date that is not in the policy (4 claims), reverses the direction of a changed threshold, swaps its old and new value, cites a change that does not exist, or leaves two changes out. Every faulty claim is rejected and the nine changes are described by template claims built from the diff, so the published summary stays complete. Reproduce with `credit-risk policy-diff` and `credit-risk policy-diff --provider careless`; `--old` and `--new` compare any two versions.

### Reason code stability (synthetic data)

6,000 generated borrowers with a 15% default rate, shuffled and split in half. Models are fitted on the first half, and the reasons of 500 applicants from the second half are recomputed after multiplicative noise on income, utilization and debt ratio (five repeats per level) and after refitting on five bootstrap resamples of the training half. Agreement is with the reasons from the original inputs and the original fit.

| Model | Source of variation | First reason unchanged | Mean Jaccard | Identical ordered list |
| --- | --- | --- | --- | --- |
| Logistic | Noise 1% | 0.998 | 0.993 | 0.969 |
| Logistic | Noise 5% | 0.975 | 0.971 | 0.850 |
| Logistic | Noise 10% | 0.942 | 0.937 | 0.720 |
| Logistic | Bootstrap refit | 0.813 | 0.785 | 0.298 |
| Scorecard | Noise 1% | 0.994 | 0.996 | 0.982 |
| Scorecard | Noise 5% | 0.976 | 0.974 | 0.909 |
| Scorecard | Noise 10% | 0.955 | 0.951 | 0.831 |
| Scorecard | Bootstrap refit | 0.808 | 0.727 | 0.250 |

The first reason is robust to reporting noise of the size seen in stated income, but the full ordered list of up to four reasons is not, and a refit on a resample of the same data changes the list for about 70% of applicants. Most of the change is in the third and fourth reasons, whose contributions are small and close together. For the logistic model, the first reason survives a refit for 58% of applicants in the lowest third of the gap between the two largest contributions and for 99% in the highest third. Reproduce with `credit-risk reason-stability --n 6000`.

### Fairness mitigation (synthetic data)

20,000 generated borrowers with a 15% default rate, split 40/30/30 into training, calibration and test samples, grouped into the six age bands of the fairness report. The generator makes young borrowers markedly riskier, so the profit-optimal single cut-off approves the youngest band at a quarter of the rate of the most-approved band. Cut-offs are chosen on the calibration sample; all figures are on the test sample, with the default cost assumptions (LGD 0.45, margin 0.08).

| Strategy | Profit per applicant | Approval rate | Bad rate, approved | Min. disparate impact | Max. equal opportunity gap | Profit cost |
| --- | --- | --- | --- | --- | --- | --- |
| Single cut-off | 0.0280 | 0.692 | 0.075 | 0.244 | 0.625 | 0.0% |
| Four-fifths floor | 0.0265 | 0.764 | 0.086 | 0.790 | 0.153 | 5.4% |
| Equal opportunity floor (0.95) | 0.0239 | 0.827 | 0.096 | 0.901 | 0.082 | 14.6% |
| Demographic parity | 0.0237 | 0.772 | 0.093 | 0.926 | 0.132 | 15.6% |
| Equal opportunity | 0.0245 | 0.753 | 0.090 | 0.948 | 0.068 | 12.6% |
| Reweighing | 0.0255 | 0.730 | 0.085 | 0.828 | 0.081 | 9.1% |

The four-fifths floor is the cheapest way to meet the four-fifths rule, but it misses it slightly on the test sample (0.790) because the floor was met exactly on the calibration sample; a margin above 0.8 is needed in practice. Reweighing keeps a single cut-off, so it applies one standard to all applicants, and meets the rule at about 9% of profit. The parity rules remove most of the disparity at 13% to 16% of profit. Reproduce with `credit-risk fairness-mitigation --n 20000`.

### Power of the validation tests (closed form)

Sample sizes for 80% power at a one-sided 5% level, from `credit-risk power`. They do not depend on data. The AUC rows give the defaults needed to detect a fall from the development AUC; the binomial rows give the obligors a grade needs before its test can detect a default rate that is a multiple of its PD.

| Development AUC | Drop | Default rate | Defaults | Sample |
| --- | --- | --- | --- | --- |
| 0.72 | 0.02 | 0.50 | 2,020 | 4,040 |
| 0.72 | 0.02 | 0.05 | 1,353 | 27,060 |
| 0.72 | 0.05 | 0.50 | 331 | 662 |
| 0.72 | 0.05 | 0.05 | 219 | 4,380 |
| 0.80 | 0.05 | 0.05 | 188 | 3,760 |

| Grade PD | True rate / PD | Obligors | Expected defaults |
| --- | --- | --- | --- |
| 0.005 | 1.5 | 6,024 | 30.1 |
| 0.005 | 2.0 | 1,811 | 9.1 |
| 0.02 | 1.25 | 5,367 | 107.3 |
| 0.02 | 1.5 | 1,469 | 29.4 |
| 0.10 | 1.5 | 270 | 27.0 |

The binomial test needs roughly the same number of expected defaults at every PD level, about 30 for an understatement by half and about 100 for one by a quarter, so low-PD grades need thousands of obligors before a non-rejection means anything. At a 5% default rate the AUC test needs fewer defaults than at 50%, because each default is compared with more non-defaults, but a sample several times larger. Power also rises with the AUC itself, since its estimate is less variable near one. A 20% holdout of the 16,714 benchmark rows has 3,343 borrowers; at a 50% default rate, a drop of 0.02 would be detected with power 0.73 from an AUC of 0.72 and 0.87 from the 0.835 of the exploration notebook.

### Segmentation of thin-file borrowers (synthetic data)

20,000 generated borrowers with a 20% default rate; thin-file borrowers have at most five open credit lines (19.2% of the sample). Outcomes are redrawn from a logistic model on standardized drivers in which the thin-file coefficients are $\beta + h\,\delta$: with $h = 1$, utilization and income weigh more and delinquency less for thin files. Each design is fitted on a 70% split stratified by segment and outcome and evaluated on the remaining 6,000 borrowers. Differences are against the pooled model on the same borrowers, with DeLong p-values.

| $h$ | Segment | Design | ROC-AUC | Difference | p-value | Observed / expected | HL p-value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Thin file | Pooled | 0.814 | | | 0.958 | 0.785 |
| 0 | Thin file | Interaction | 0.812 | -0.002 | 0.455 | 0.959 | 0.396 |
| 0 | Thin file | Separate | 0.812 | -0.002 | 0.454 | 0.956 | 0.368 |
| 1 | Thin file | Pooled | 0.850 | | | 1.046 | 0.004 |
| 1 | Thin file | Interaction | 0.879 | 0.028 | <0.001 | 1.012 | 0.269 |
| 1 | Thin file | Separate | 0.879 | 0.028 | <0.001 | 1.008 | 0.298 |
| 1 | Established | Interaction | 0.811 | 0.001 | 0.189 | 0.980 | 0.107 |

Without heterogeneity, neither segmented design improves on the pooled model in either segment, and both lose a little thin-file AUC to estimation noise. With $h = 1$ the pooled model is still well ranked overall but miscalibrated within the thin segment (Hosmer-Lemeshow p = 0.004), and both segmented designs recover 0.028 of AUC there and restore calibration. The interaction and separate designs perform alike at this size, since the thin-file model has 41 events per parameter; the interaction model is preferred in practice because it is one model to monitor and recalibrate. Reproduce with `credit-risk segmentation --n 20000 --heterogeneity 0 1`.

### Rating stability across refits (synthetic data)

40,000 generated borrowers with a 10% default rate, spread over 24 monthly vintages. Each refit is trained on 12 months, refits move forward by two months, and all five refits score the same out-of-time panel of the last four months (6,666 borrowers) on an eight-grade master scale with log-spaced boundaries from 1% to 50%. A shift of 1 assigns borrowers with higher utilization to later vintages. Migration statistics are averages over the four pairs of consecutive refits; rank order is the lowest Kendall tau over the refits, using grades with at least 30 panel borrowers.

| Shift | Model | Panel AUC | Lowest rank-order tau | Same grade | Mean notch change | Shorrocks index | Borrower tau |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Logistic | 0.799-0.800 | 0.857 | 0.943 | 0.057 | 0.064 | 0.971 |
| 0 | HistGBM | 0.792-0.797 | 0.905 | 0.768 | 0.233 | 0.320 | 0.874 |
| 1 | Logistic | 0.780-0.781 | 1.000 | 0.915 | 0.085 | 0.122 | 0.952 |
| 1 | HistGBM | 0.761-0.772 | 1.000 | 0.707 | 0.300 | 0.378 | 0.825 |

Both models keep the grade order of default rates, and almost every move is a single notch. At the same discrimination, however, a refit of the boosted model moves about a quarter of the panel to another grade against about 6% for the logistic model, because its piecewise constant PDs change with the trees of each fit. Population drift raises migration for both. The rank-order failures of the logistic model without drift are inversions between the two best grades, which together hold under 600 panel borrowers and fewer than ten defaults. Reproduce with `credit-risk rating-stability --shift 0 --model hist_gbm`.

### Global surrogate of the boosted model (synthetic data)

16,714 generated borrowers with a 50% default rate on an 80/20 stratified split. Regression trees with at least 50 borrowers per leaf are fitted to the training log-odds of histogram gradient boosting and compared with it on the test sample. Decisions use the PD cut-off at which the boosted model approves 70% of the training sample (0.595), applied to both.

| Depth | Leaves | $R^2$ of log-odds | Spearman | Decision agreement | Kappa | Surrogate AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 0.419 | 0.558 | 0.820 | 0.516 | 0.596 |
| 3 | 8 | 0.781 | 0.841 | 0.820 | 0.516 | 0.683 |
| 4 | 16 | 0.848 | 0.888 | 0.862 | 0.672 | 0.701 |
| 6 | 52 | 0.925 | 0.940 | 0.902 | 0.755 | 0.717 |
| 8 | 105 | 0.950 | 0.964 | 0.927 | 0.826 | 0.726 |

The boosted model has a test AUC of 0.733. A depth-3 tree explains 78% of the variance of its log-odds and splits first on delinquency severity, then on utilization and age. Its decisions agree with the model for 82% of applicants, but only because its eight leaves reduce to a single severity split at this cut-off; agreement starts to rise at depth 4. A tree of 50 or more leaves is needed for kappa above 0.75, at which point it is no longer simpler to read than the SHAP summary. The surrogate is therefore a description of the model for reviewers and not a substitute for it. Reproduce with `credit-risk surrogate --rules-depth 3`.

### Sequential monitoring (synthetic data)

10,000 generated borrowers; a logistic model fitted on half of them scores the other half, which serves as both the reference sample and the pool from which batches of 200 applicants are drawn. Outcomes are drawn from the model PDs, so the model is calibrated until the shift. A population shift draws applicants with weights $\propto \exp\{\tau\,\mathrm{logit}(p)\}$; a calibration shift multiplies the true default odds by $r$. The charts are the two-sided CUSUM with $k = 0.5$, $h = 4$ and the EWMA with $\lambda = 0.2$, $L = 3$; the shift starts at the first batch, and 300 streams of 500 batches are simulated per scenario. Run lengths are in batches; streams without an alarm count as infinite in the median.

| Shift | Default rate after shift | CUSUM median | EWMA median | Share alarmed, CUSUM / EWMA |
| --- | --- | --- | --- | --- |
| None (score) | 0.498 | 125.5 | 384 | 0.95 / 0.59 |
| $\tau = 0.05$ | 0.509 | 9 | 11 | 1.00 / 1.00 |
| $\tau = 0.10$ | 0.520 | 4 | 3 | 1.00 / 1.00 |
| None (calibration) | 0.498 | 122 | 385 | 0.94 / 0.61 |
| $r = 1.10$ | 0.518 | 15 | 21 | 1.00 / 1.00 |
| $r = 1.25$ | 0.544 | 5 | 5 | 1.00 / 1.00 |

In control, the CUSUM median of about 120 batches is close to the theoretical ARL0 of 168 for this design (the median of a roughly geometric run length is below its mean), and the EWMA alarms far less often. A rise of about one point in the mean PD is flagged within about ten batches by either chart. A single-batch test does not see it: over 200 simulated batches, the score PSI averages 0.049 under $\tau = 0.05$ and 0.047 with no shift, and exceeds 0.1 in 2.5% of batches in both cases. The charts trade false alarms against delay through $h$ and $L$, so these limits should be set from the in-control run length a team can tolerate. Reproduce with `credit-risk sequential --n-sim 300 --horizon 500`.

### Spline GAM benchmark (synthetic data)

16,714 generated borrowers (the size of the benchmark) with the generator's default 50% default rate, on the configured 80/20 stratified split. The GAM uses the engineered features without the log transforms, 8 knots and $\lambda = 10$. DeLong p-values are against the highest AUC. The numbers describe the generator, whose log-odds are close to additive, and should not be read as a ranking of the methods on real data.

| Model | ROC-AUC | Gini | KS | Brier | ECE | DeLong p |
| --- | --- | --- | --- | --- | --- | --- |
| Spline GAM | 0.721 | 0.441 | 0.340 | 0.213 | 0.026 | |
| HistGBM | 0.716 | 0.432 | 0.333 | 0.214 | 0.029 | 0.034 |
| Scorecard | 0.715 | 0.430 | 0.335 | 0.215 | 0.024 | 0.013 |

The largest terms are delinquency severity (log-odds range 4.3), age (2.2) and revolving utilization (1.7), each monotone in the expected direction without any constraint; dependents, open lines and the household ratios have non-monotone curves of small range. Reproduce with `credit-risk synthesize syn.csv --n 16714 --seed 0` followed by `credit-risk gam --data syn.csv`.

## Architecture

```mermaid
flowchart LR
    A[Raw CSV] --> B[Schema validation]
    B --> C[Feature engineering]
    C --> D[Models: logistic, scorecard, GBMs]
    D --> E[Calibration and cost-based cut-off]
    E --> F[Decision]
    D --> G[SHAP attributions]
    G --> H[Reason codes]
    H --> I[LLM adverse action notice]
    F --> I
    H --> J[Policy retrieval]
    J --> K[LLM analyst summary]
    I --> L{Grounding checks}
    K --> L
    L -->|pass| M[Output]
    L -->|fail| N[Template or manual review]
    C --> O[PSI drift monitoring]
```

### Project structure

```
.
├── .github/workflows/              CI, release, weekly monitoring and dependency workflows
├── app/streamlit_app.py            single-applicant scoring app
├── configs/default.yaml            split, model and cost parameters
├── configs/llm_budgets.yaml        cost, call and latency budgets per LLM task
├── configs/monitoring.yaml         amber and red limits of the monitoring job
├── configs/model_inventory.yaml    owner, intended use and risk ratings for the inventory
├── data/README.md                  dataset source, dictionary and validation rules
├── docs/                           methodology, LLM design, model card, runbook
├── notebooks/                      exploration notebook, validation figures on synthetic data
├── src/credit_risk/
│   ├── cli.py                      credit-risk command
│   ├── config.py                   typed YAML configuration, checked against its JSON Schema
│   ├── data/                       schema, loader, synthetic generators, vintages,
│   │                               credit cycles, performance histories, application texts,
│   │                               loan book at origination and reporting dates, workouts
│   ├── features/                   engineered features, WoE binning
│   ├── models/                     pipelines, scorecard, spline GAM, MLP, stacking, registry, tuning,
│   │                               conformal, prior shift, reject inference, survival, LGD,
│   │                               persistence with integrity manifests and lineage, staged
│   │                               bundle registry, ONNX export
│   ├── evaluation/                 credit metrics, calibration, DeLong, thresholds, cost
│   │                               sensitivity, comparison, power, segmentation,
│   │                               rating stability across refits, expected maximum profit,
│   │                               missing data study, label noise, multiplicity,
│   │                               feature selection stability, learning curves,
│   │                               time-ordered cross-validation, cost-sensitive training
│   ├── explain/                    SHAP, reason codes, PDP/ICE, counterfactuals, fairness,
│   │                               global surrogate trees, H-statistics
│   ├── monitoring/                 drift, monitoring job, CUSUM and EWMA charts, PD change attribution,
│   │                               experiment tracking
│   ├── portfolio/                  rating scale, IRB capital, loss simulation,
│   │                               stress testing, PIT and TTC calibration,
│   │                               PD term structure, staging and expected credit loss,
│   │                               long-run default rate and margin of conservatism
│   ├── serving/                    batch scoring, FastAPI service, latency benchmark,
│   │                               versioned API contracts with example payloads
│   ├── reporting/                  validation figures, HTML validation report
│   ├── validation/                 leakage audit, adversarial validation, collinearity,
│   │                               validation checklist, reproducibility check,
│   │                               model inventory record and its JSON Schema
│   └── llm/                        client, prompts, notices, retrieval, extraction, bureau
│                                   consistency, structured outputs, guardrails, evaluation,
│                                   monitoring commentary, model card drafting, complaint
│                                   routing, follow-up questions after a decline,
│                                   policy change summaries, extraction confidence,
│                                   small to large provider cascade
├── constraints/                    tested dependency versions for Python 3.10 and 3.12
├── scripts/                        release checks, checks on the pinned versions
├── tests/                          unit and integration tests on synthetic data
├── CHANGELOG.md
├── Dockerfile                      API and Streamlit app stages
├── docker-compose.yml              training job, API and app on a shared model volume
├── Makefile
└── pyproject.toml
```

## Getting started

```bash
git clone https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification.git
cd Predicting-2-Year-Loan-Classification
pip install -e ".[dev]"            # core package and test tools
pip install -e ".[gbm,tune,explain,serve]"   # optional model, tuning, SHAP and API extras
pip install -e ".[nn]"             # PyTorch for the MLP baseline
pip install -e ".[report]"         # matplotlib for validation figures
pip install -e ".[onnx]"           # skl2onnx, ONNX Runtime and onnxmltools for ONNX export
pip install -e ".[app]"            # Streamlit for the single-applicant app
```

To install the exact versions used in CI, add `-c constraints/python3.12.txt` (or `python3.10.txt`) to any of these commands.

Download the dataset as described in `data/README.md`, then:

```bash
credit-risk validate "data/Credit Risk Benchmark Dataset.csv"
credit-risk train --config configs/default.yaml
credit-risk report --model artifacts/model.joblib --data artifacts/holdout.csv
credit-risk checklist --model artifacts/model.joblib --scoring applicants.csv
credit-risk compare --models logistic scorecard hist_gbm xgboost lightgbm
credit-risk compare --models hist_gbm xgboost lightgbm --monotone
credit-risk compare --models logistic hist_gbm mlp stacked
credit-risk compare --models logistic hist_gbm --n-boot 1000
credit-risk gam --models scorecard gam hist_gbm --knots 8 --lam 10
credit-risk score applicants.csv scored.csv --model artifacts/model.joblib
credit-risk drift reference.csv current.csv --fail-on-drift
credit-risk collinearity --vif-threshold 10 --corr-threshold 0.8
credit-risk reproduce --model logistic --runs 3 --atol 1e-8
credit-risk challenge holdout.csv --champion prod.joblib --challenger new.joblib
credit-risk text-ablation --signals 0 0.5 1 --dims 8 16
credit-risk oot data.csv --cutoff 2020-07 --shift 1.0
credit-risk conformal holdout.csv --model artifacts/model.joblib --alpha 0.05 0.1
credit-risk survival --n 20000 --horizons 12 24 36
credit-risk extract-eval --n 500 --provider rules
credit-risk consistency --n 1000 --misstatement-rate 0.3
credit-risk prompt-report --task extraction --versions 1 2
credit-risk reason-stability --models logistic scorecard --noise 0.01 0.05 0.1
credit-risk fairness-mitigation --ratio 0.8
credit-risk notice-attacks --show-misses
credit-risk self-consistency --k 3 5 10 20 --repeats 5
credit-risk injection-mutations --show-misses
credit-risk judge-eval --provider rules --own-author model-a
credit-risk commentary reference.csv current.csv --model artifacts/model.joblib
credit-risk llm-budget --passes 2 --cache artifacts/llm_cache.sqlite
credit-risk repair-stats --fault-rate 0.3 --max-repairs 2 --repeat 25
credit-risk benchmark --requests 300 --batch-sizes 10 100 1000
credit-risk verify-bundle artifacts/model.joblib --data "data/Credit Risk Benchmark Dataset.csv"
credit-risk monitor artifacts/holdout.csv current.csv --thresholds configs/monitoring.yaml
credit-risk sequential --batch-size 200 --k 0.5 --h 4 --lam 0.2 --L 3
credit-risk power --aucs 0.72 --drops 0.02 0.05 --pds 0.005 0.02 --multipliers 1.5 2
credit-risk segmentation --heterogeneity 0 1 --max-open-credit 5
credit-risk rating-stability --window 12 --step 2 --panel-months 4 --model logistic
credit-risk surrogate --model hist_gbm --depths 1 2 3 4 6 --rules-depth 3
credit-risk draft-card artifacts/metrics.json --provider rules --output reports/model_card_draft.md
credit-risk prompt-regression                 # --update-lock for new versions
credit-risk policy-qa --question "When is high utilization referred to an analyst?"
credit-risk context-study --retrievers tfidf bm25 --k 1 2 3 5
credit-risk retrieval-eval --k 3
credit-risk chunking-study --retriever bm25 --budget 120
credit-risk complaints --train-hard-rate 0 --test-hard-rate 1
credit-risk notice-es --codes DELINQ UTIL   # --eval for the labeled Spanish set
credit-risk noise-robustness --rates 0 0.02 0.05 0.1 0.2 --n 500
credit-risk pii-eval --n 500 --hard-rate 0.2
credit-risk selective-extract --runs 3 --target 0.99
credit-risk demo-selection --shots 1 2 4 8
credit-risk assistant --question "What is the PD of applicant A0004?" --audit-log audit.jsonl
```

`credit-risk synthesize data/synthetic.csv` writes a synthetic sample, which is enough to run every command without the real data.

## Methodology

This section summarizes the approach; [docs/methodology.md](docs/methodology.md) gives the notation, derivations, assumptions and references in full.

**Target and data.** `dlq_2yrs = 1` if the borrower was 90 or more days past due within two years. The benchmark has 16,714 borrowers and ten numeric attributes. Its default rate is far higher than in a production portfolio, which matters for calibration and cut-offs.

**Features.** Debt and income per household member, credit-to-income, a delinquency severity score $s = 1\cdot n_{30\text{-}59} + 2\cdot n_{60\text{-}89} + 3\cdot n_{90+}$ that replaces three counts with pairwise correlations near 0.99, and $\log(1+x)$ transforms of skewed amounts.

**Text features.** The benchmark has no text field, so `data/synthetic_text.py` attaches a short loan-purpose statement to each row. The purpose category $k$ is drawn with probability $\pi_k \propto p_k \exp\{\gamma\, s_k (2y-1)\}$, where $p_k$ is a prior share, $s_k$ a risk shift and $\gamma$ a signal strength; $\gamma = 0$ gives text that is independent of the outcome. `TextEmbedder` turns the text into $d$ dense features, either by TF-IDF on word unigrams and bigrams followed by truncated SVD (latent semantic analysis; Deerwester et al., 1990) or by Sentence-BERT embeddings reduced with PCA. The reduction is fitted inside the pipeline, so no test-fold vocabulary leaks into training. The ablation compares structured, text-only and combined feature sets on identical repeated $K$-fold splits. Fold AUC differences $d_j$ are tested with the corrected resampled $t$-statistic $t = \bar d \,/\, \sqrt{(1/J + n_{\text{test}}/n_{\text{train}})\, \hat\sigma_d^2}$ of Nadeau and Bengio (2003), because the usual paired $t$-test ignores the overlap between training sets and is anti-conservative.

**Scorecard.** Each attribute is binned on quantiles, adjacent bins are merged until the default rate is monotonic, and bins are encoded by Weight of Evidence $\mathrm{WoE}_i = \ln(g_i/G) - \ln(b_i/B)$. Information Value $\sum_i (g_i/G - b_i/B)\,\mathrm{WoE}_i$ ranks attributes. A logistic model on WoE values is scaled to points with $\text{score} = \text{offset} + \text{factor}\cdot\ln(\text{odds}_{good})$, $\text{factor} = \text{pdo}/\ln 2$ (Siddiqi, 2006).

**Model comparison.** All models are fitted on the same stratified split. ROC-AUC differences are tested with the DeLong et al. (1988) method for correlated ROC curves, using the fast midrank algorithm of Sun and Xu (2014). Hyperparameters are tuned with Optuna (Akiba et al., 2019) inside nested cross-validation, so the reported score is not inflated by model selection.

**Neural network baseline.** `models/neural.py` provides a scikit-learn compatible multilayer perceptron in PyTorch (`mlp` in the registry), trained with AdamW and early stopping on validation log loss. Numerical inputs are standardized and clipped, or encoded piecewise linearly on quantile bins (Gorishniy et al., 2022), which gives the network a step-like view of each attribute similar to tree splits. Tree ensembles usually match or beat such networks on tabular data of this size (Grinsztajn et al., 2022); the MLP is there to test that on this data. Weights are stored as arrays, so a fitted network saves and loads with the same `joblib` bundle as the other models.

**Stacking.** `models/stacking.py` combines registry models (`stacked` in the registry, by default logistic, scorecard and histogram boosting). Each base model predicts every training row from a fit on the other folds, and a logistic meta-learner with non-negative weights on the base log-odds combines these out-of-fold predictions (Wolpert, 1992; Breiman, 1996). The meta-learner is fitted on the unweighted log loss, so it also recalibrates base models trained with balanced class weights. The fitted stack reports its weights and the out-of-fold AUC of every base model.

**Spline GAM.** `models/gam.py` fits $\mathrm{logit}\,P(y=1 \mid x) = \beta_0 + \sum_j f_j(x_j)$, where each $f_j$ is a cubic B-spline on equally spaced knots over the 1st to 99th percentile of $x_j$, with a second-order difference penalty $\lambda \sum_j \lVert D_2 \beta_j \rVert^2$ on its coefficients (P-splines; Eilers and Marx, 1996). The penalty leaves straight lines unpenalized, so a large $\lambda$ reduces the model to a logistic regression on the clipped inputs. It is fitted by penalized iteratively reweighted least squares; the inverse penalized Hessian serves as the Bayesian covariance of the coefficients (Wood, 2017) and gives pointwise 95% bands for each curve and the effective degrees of freedom of each term. Each term is centred on the training sample, so its contribution to a score is an exact additive attribution and needs no SHAP approximation. Log transforms are left out, since a spline of the raw input already spans them. The GAM is in the registry as `gam`; `credit-risk gam` writes the shape functions and compares it with the scorecard and gradient boosting on the same split.

**Monotonic constraints.** The boosting models can be fitted with expected directions per input: PD non-decreasing in utilization, debt ratio and delinquency severity, non-increasing in age and income, and free for the others. The constraint is checked after fitting as the share of ICE curves that move in the wrong direction, which must be zero. This prevents reason codes that contradict credit judgment.

**Uncertainty.** `credit-risk compare --n-boot B` and the training report give a stratified bootstrap interval for every metric, including approval rate, bad rate and profit per applicant at a fixed cut-off. All models share the same resamples. Differences between models are still judged with paired tests, since overlapping intervals do not imply an insignificant difference.

**Calibration.** Probabilities are checked with the Brier score, expected calibration error and the Hosmer-Lemeshow test, and corrected with Platt scaling or isotonic regression on held-out data (Niculescu-Mizil and Caruana, 2005). Because the benchmark default rate is far above that of a real portfolio, PDs are mapped to a target rate $\pi'$ by the log-odds shift $\operatorname{logit}\hat p' = \operatorname{logit}\hat p + \operatorname{logit}\pi' - \operatorname{logit}\pi_w$, where $\pi_w$ is the effective rate of the weighted training sample (Saerens et al., 2002). If $\pi'$ is unknown it is estimated from unlabeled scores by EM. `credit-risk score --target-rate` adds the adjusted PD to the output; decisions are unchanged because the ranking is.

**Choice of calibration map.** `evaluation/calibration_selection.py` compares Platt scaling, isotonic regression and beta calibration, $\operatorname{logit} q = a \ln p - b \ln(1 - p) + c$ with $a, b \ge 0$ (Kull et al., 2017), which contains the identity and can correct scores that are too extreme on one side only. The map with the lowest cross-validated log loss on the calibration sample is selected, since log loss is strictly proper and penalizes the overfitting of flexible maps on held-out folds. The effect is measured at the break-even cut-off: approval rate, bad rate among approved applicants and profit per applicant on a test sample (`credit-risk calibration-select`).

**Cut-off.** Approving a loan earns margin $m$ with probability $1-\mathrm{PD}$ and loses $\mathrm{LGD}$ with probability $\mathrm{PD}$, so with calibrated PDs the break-even cut-off is $\mathrm{PD}^* = m/(m+\mathrm{LGD})$. The package also searches the empirical profit curve, since PDs are never perfectly calibrated. LGD, EAD and margin are set in `configs/default.yaml` and are assumptions, not estimates. `evaluation/sensitivity.py` therefore re-optimizes the cut-off over a grid of LGD, margin and EAD values and reports the regret of keeping the base cut-off at each point, together with a one-at-a-time tornado table that separates the profit change at the current cut-off from the change after re-optimizing. EAD scales profit without moving the cut-off, since gains and losses are both proportional to it.

**Expected maximum profit.** AUC weights every cut-off equally, although a lender operates near one. `evaluation/emp.py` computes the expected maximum profit of Verbraken et al. (2014). Rejecting applicants in decreasing order of PD, let $R_1(t)$ and $R_0(t)$ be the fractions of defaulters and good borrowers rejected at cut-off $t$. With default prior $\pi_1$, loss fraction $\lambda$ and return $r$ on a good loan, the profit per applicant against approving everyone is $P(t;\lambda) = \lambda \pi_1 R_1(t) - r \pi_0 R_0(t)$, and $\mathrm{EMP} = \mathbb{E}_\lambda[\max_t P(t;\lambda)]$, where $\lambda$ has mass $p_0$ at 0, mass $p_1$ at 1 and is uniform in between (defaults $p_0 = 0.55$, $p_1 = 0.1$, $r = 0.2644$). The maximum is attained on the upper convex hull of the ROC curve, and each hull vertex is optimal on an interval of $\lambda$ bounded by $r \pi_0 \Delta R_0 / (\pi_1 \Delta R_1)$ for its adjacent edges, so the integral is computed in closed form; a test compares it with a brute-force grid over $\lambda$ and all cut-offs. The expected rejection rate at the optimal cut-offs is reported alongside. Both depend on the prior, so a sample drawn with other class proportions than the portfolio should be evaluated with `--prior`.

**Label noise.** Delinquency flags come from bureau records that contain errors (Frénay and Verleysen, 2014 survey the consequences for classifiers). `evaluation/label_noise.py` corrupts the training labels under symmetric flips, missed defaults and flips whose probability depends on an input, and measures AUC, Brier score, ECE, calibration in the large and the change in standardized coefficients on clean test labels. Under class-conditional noise the noisy class probability is $\tilde p(x) = \rho_0 + (1 - \rho_0 - \rho_1)\,p(x)$, an increasing function of $p(x)$, so ranking is preserved and calibration can be recovered when the flip rates are known (Natarajan et al., 2013). Suspect labels are found by confident learning (Northcutt et al., 2021): a row is flagged when the out-of-fold probability of the other class reaches the average probability of that class among rows carrying its label, and rows are ranked by the probability given to their own label.

**Predictive multiplicity.** Many models fit a credit sample almost equally well (Breiman, 2001), and they need not agree on individual applicants. `evaluation/multiplicity.py` fits candidates over hyperparameters and bootstrap resamples, keeps the $\varepsilon$-Rashomon set of models whose validation AUC is within $\varepsilon$ of the best, and measures on a separate test sample the ambiguity, the share of applicants whose decision at the cut-off some member reverses relative to the chosen model, and the discrepancy, the largest share reversed by a single member (Marx et al., 2020). The same measures at a decline rate fixed to that of the chosen model isolate disagreement in ranking from disagreement in the level of the PDs, and the range of PD across the set is reported by band of the chosen model's PD.

**Feature selection stability.** A selected set that changes with the sample cannot be defended as the risk drivers of the portfolio. `evaluation/selection_stability.py` repeats L1 logistic selection over a grid of penalties and the Information Value screen on bootstrap samples and reports the stability estimator of Nogueira et al. (2018), $\hat\Phi = 1 - \frac{1}{d}\sum_f s_f^2 \big/ \left[\frac{\bar k}{d}(1 - \frac{\bar k}{d})\right]$, where $s_f^2$ is the unbiased variance of the selection indicator of feature $f$ and $\bar k$ the mean set size. $\hat\Phi$ is 1 for identical sets and has expectation 0 under random selection with the same sizes, which the mean pairwise Jaccard index, reported alongside, does not. Intervals resample the runs, and selection frequencies per feature show which features carry the instability (compare stability selection, Meinshausen and Bühlmann, 2010).

**Learning curves.** Whether more development data is worth collecting, and which model family benefits from it, is read from learning curves (Perlich et al., 2003). `evaluation/learning_curve.py` fits each model on stratified subsamples of increasing size, evaluates AUC, Brier score and the calibration slope of Cox (1958) on a fixed test sample with bands over repeated draws, and fits $\operatorname{AUC}(n) = a - b\,n^{-c}$ to the mean AUC (Figueroa et al., 2012). The asymptote $a$ and the size $n_\delta = (b/\delta)^{1/c}$ at which the gap falls below $\delta$ are reported only when the standard error of $a$ is small; a curve that has not bent supports near projections only.

**Time-ordered cross-validation.** Random folds treat applicants as exchangeable, while a deployed model scores vintages it has not seen. `evaluation/temporal_cv.py` compares stratified K-fold cross-validation with expanding-window folds over vintages (Tashman, 2000; Bergmeir and Benítez, 2012) as a basis for model selection, on synthetic vintages whose risk drivers change over time. Candidates differ in family and in the half-life of an exponential recency weight; each scheme is judged by the future AUC of the candidate it selects, its regret against the best candidate, its optimism and the rank correlation between its scores and the future AUC.

**Cost-sensitive training.** Misclassification costs can enter at training, through class or example weights, or at the decision, through the cut-off. `evaluation/cost_sensitive.py` compares an unweighted model with the applicant-level break-even PD $m_i/(m_i + L_i)$ (Elkan, 2001), a single profit-optimal cut-off, class weights from mean costs, cost-proportionate example weights $L_i E_i$ for defaults and $m_i E_i$ for good loans with a decision at 0.5 (Zadrozny et al., 2003), and balanced class weights. Strategies are compared on realized profit with paired bootstrap intervals, on approval and bad rates, and on the calibration of their scores as PDs.

**Missing data.** Scoring data will have missing values, and how they arise decides which treatment is safe. `evaluation/missing_data.py` injects missing values under the three mechanisms of Rubin (1976): missing completely at random, at random given an observed input, and not at random, where the probability $\sigma(a + s\,z)$ depends on the normal score $z$ of the value itself and $a$ is solved to give the target rate. The raw inputs are imputed before the engineered features are derived, so a ratio is computed from an imputed income instead of being imputed separately from it. The strategies are median imputation, median imputation with missing indicators, iterative imputation by chained Bayesian ridge regressions (van Buuren and Groothuis-Oudshoorn, 2011), all followed by a logistic model, and gradient boosting with its native handling, which learns at each split on which side missing values go. Every strategy sees the same draws, and the loss in AUC is measured against the same model family on complete data.

**Reject inference.** Outcomes exist only for approved applicants. `models/reject_inference.py` implements the approved-only baseline, inverse-probability reweighting with a fitted approval model, fuzzy augmentation, hard cut-off augmentation and parceling with an inflation factor, and `data/through_the_door.py` generates a population in which the outcomes of rejects are known, so each method can be scored against the truth. Every method depends on an assumption about the rejects that the data cannot test (Hand and Henley, 1993).

**Conformal sets and PD intervals.** On a calibration sample not used in training, label-conditional (Mondrian) conformal prediction gives each applicant a set of outcomes that cannot be excluded at level $\alpha$, with coverage of at least $1-\alpha$ within each class (Vovk et al., 2005). Applicants with the set $\{0\}$ are approved, $\{1\}$ declined, and the rest referred to an underwriter. Inductive Venn-Abers prediction (Vovk and Petej, 2014) returns an interval $[p_0, p_1]$ for the PD and a merged estimate $p_1/(1-p_0+p_1)$; the interval widens where calibration data are sparse.

**Time to default.** The binary target hides when a default occurs and discards accounts that leave observation early. `models/survival.py` fits a discrete-time hazard model: each account contributes one row per month observed, and a logistic regression on those rows estimates $h(t \mid x) = \Pr(T = t \mid T \ge t, x) = \operatorname{expit}(\alpha_{k(t)} + x^\top\beta)$ with a piecewise-constant baseline. This likelihood is the discrete-time survival likelihood with right censoring (Allison, 1982). The cumulative PD at any horizon is $1 - \prod_{s \le t}\{1 - h(s \mid x)\}$, so one model gives the 12-month PD and the lifetime PD that IFRS 9 stage 2 and CECL require. Since the benchmark has no default dates, `data/survival.py` simulates monthly histories from a known hazard with independent censoring, and the fitted model is checked against the true PD of each account, against Kaplan-Meier, and with Harrell's C.

**Explainability.** Linear models are explained in closed form, $\phi_j = \beta_j (x_j - \mathbb{E}[x_j])$, and tree ensembles with TreeSHAP (Lundberg and Lee, 2017). In both cases the attributions add up to the model's log-odds. Attributions of engineered features are summed back to the borrower attribute they come from, and the largest positive groups become up to four reason codes, as Regulation B requires for adverse action notices.

**Counterfactuals and recourse.** Reason codes say why an applicant was declined; a counterfactual says what would change the decision. `explain/counterfactual.py` searches for one over raw attributes with the model treated as a black box, under two restrictions taken from the actionable recourse literature (Wachter et al., 2018; Ustun et al., 2019): age, dependents, past delinquencies and real estate loans are immutable, and the other inputs move only in the direction a borrower can achieve (utilization, debt ratio and open lines down, income up by at most 30%). A greedy search takes the move with the largest fall in PD per unit of scaled change until the PD falls below the cut-off, and a pruning pass reverts every change that is not needed. The output for a set of declines gives the share with recourse, its cost and the proposed values. A decline whose risk comes only from immutable inputs has no recourse, and the report states that rather than inventing advice.

**Stability of reason codes.** A notice should not change when nothing material has changed. `explain/reason_stability.py` measures agreement between the reasons for the same applicants under two kinds of variation: multiplicative noise $x' = x\,e^{\sigma z}$, $z \sim N(0,1)$, on income, utilization and debt ratio, with counts and age left fixed, and refits of the model on bootstrap resamples of the training data with the attribution background held fixed. Agreement is the share of applicants with the same first reason, the mean Jaccard index of the reason sets and the share with an identical ordered list, also reported by tercile of the gap between the two largest group contributions. A small gap identifies applicants whose principal reason is close to a tie and should be reviewed before a notice is issued.

**Interaction strength.** Reason codes and partial dependence describe one input at a time. `explain/interactions.py` computes Friedman's $H$-statistic for every pair of raw inputs of the boosted model on the log-odds scale, $H^2_{jk} = \sum_i [PD_{jk} - PD_j - PD_k]^2 / \sum_i PD_{jk}^2$ with centred partial dependences at sampled rows (Friedman and Popescu, 2008), and its unnormalized version $H^{\mathrm{abs}}_{jk}$, the root mean interaction effect in log-odds units, which stays stable for inputs with weak effects. Because a flexible model shows interactions even in additive data, each pair is compared with a parametric bootstrap under no interaction: outcomes are drawn from an additive boosting model with one input per tree, the model is refitted, and a pair is flagged when $H^{\mathrm{abs}}$ exceeds the Bonferroni-corrected limit of a $t$ prediction interval from those refits. The synthetic generator accepts a planted utilization by age interaction to check that the test finds it.

**Fairness.** Age is a model input and a protected basis. The fairness report gives approval rates, disparate impact against the most-approved band (four-fifths rule) and the difference in approval rates among borrowers who did not default (equal opportunity), with 62 and over as a separate band. `explain/fairness_mitigation.py` then prices each fairness constraint: group-specific cut-offs that lift every band to a four-fifths or equal opportunity floor with the smallest change, cut-offs that equalize approval or non-defaulter approval rates (Hardt et al., 2016), and reweighing of the training data so that age band and outcome are independent (Kamiran and Calders, 2012). Cut-offs are set on a calibration sample, and the cost of each constraint is the fall in profit per applicant on a separate test sample. Group-specific cut-offs apply different standards by age, so the output is evidence for a policy discussion, not a deployable rule.

**Monitoring.** The Population Stability Index $\sum_i (a_i - e_i)\ln(a_i/e_i)$ is computed per input and on the score; values above 0.25 are flagged. Every training run records hashes of the configuration and data, library versions and the git commit. `credit-risk monitor holdout.csv current.csv` combines input and score PSI, the change in the approval rate at the stored cut-off, calibration (ECE in excess of its noise floor at the sample size, the observed to expected default ratio and Hosmer-Lemeshow) and the fall in AUC into one report, grades each check green, amber or red against the limits in `configs/monitoring.yaml`, and exits non-zero on red. Outcome-based checks run only once the current sample has enough defaults. A scheduled GitHub Actions workflow runs the job weekly on synthetic samples and publishes the report as the job summary.

**Sequential monitoring.** A single-sample test sees a small persistent shift late, because each batch alone carries little evidence. `monitoring/sequential.py` standardizes two batch statistics that are close to $N(0, 1)$ while the process is in control: the mean log-odds of the PD in batch $t$ against the reference, $z_t = (\bar\ell_t - \mu_0)/(\sigma_0/\sqrt{n_t})$, and the excess of observed over expected defaults, $z_t = (\sum_i y_i - \sum_i p_i)/\sqrt{\sum_i p_i(1 - p_i)}$. Each feeds a two-sided CUSUM, $S_t^{+} = \max(0, S_{t-1}^{+} + z_t - k)$ with its mirror $S_t^{-}$ and an alarm above $h$ (Page, 1954), and an EWMA, $E_t = \lambda z_t + (1-\lambda)E_{t-1}$ with time-varying limits $\pm L\sqrt{\lambda/(2-\lambda)\,[1-(1-\lambda)^{2t}]}$ (Roberts, 1959; Lucas and Saccucci, 1990). Run lengths are estimated by simulation; on standard normal input the implementation reproduces the tabulated ARL0 of about 168 and the delay of about 8.4 batches at a one standard deviation shift for $k = 0.5$, $h = 4$ (Montgomery, 2009). The reference mean and standard deviation are estimates, and their error adds the same bias to every batch, so the reference sample should be much larger than a batch; otherwise the in-control run length is shorter than the simulation suggests.

**Attribution of a change in mean PD.** `monitoring/pd_attribution.py` explains a shift in the mean PD between a reference and a current sample by input group. With the model fixed, $v(S)$ is the mean PD over pairs of rows when the groups in $S$ take their values from the current row and the others from the reference row, so $v(\emptyset)$ and $v(G)$ are the two sample means; the Shapley values of the groups (Shapley, 1953) add up exactly to the change. For a linear model a group's value is $\sum_{j \in g} \beta_j(\bar x_{Bj} - \bar x_{Aj})$. The groups follow the reason code groups and keep related inputs, such as the three delinquency counts, together, since pairing rows breaks dependence between groups. Above 100,000 pairs the same random pairs serve every coalition, which keeps the result additive and its Monte Carlo error small.

**Leakage audit.** `credit-risk leakage-audit` runs three screens on the development split before any model is fitted (Kaufman et al., 2012). Each input is scored alone by its oriented ROC-AUC, $\max(A, 1 - A)$, on the rows where it is present; no single bureau attribute should approach perfect separation of two-year delinquency, so an AUC of 0.9 or more is reported as a probable target proxy. Column names are matched against terms for information recorded after the outcome (charge-off, recovery, collection, status). Test rows that are exact copies of a training row, or lie within a distance $\varepsilon$ of one after centring on the training median and scaling by the interquartile range, are counted, since they make holdout metrics optimistic; identical inputs with conflicting labels are counted as a measure of irreducible noise. The split uses the training seed and test size, so the figures describe the holdout that is actually reported. The command exits with status 1 under `--fail-on-finding`, which makes it usable as a pipeline gate.

**Adversarial validation.** PSI compares one input at a time and misses shifts in the joint distribution. `credit-risk adversarial reference.csv current.csv` labels development rows 0 and scoring rows 1 and fits a shallow, regularized gradient boosting classifier by stratified cross-validation (a classifier two-sample test; Lopez-Paz and Oquab, 2017). An out-of-fold AUC whose DeLong interval excludes 0.5 and that reaches 0.55 is reported as a material shift; the floor keeps large samples from flagging differences too small to matter. The inputs behind the shift are ranked by the mean drop in fold AUC when each is permuted. The out-of-fold probabilities $p(x)$ give density-ratio weights $w(x) = \frac{p(x)}{1-p(x)} \cdot \frac{n_{\mathrm{ref}}}{n_{\mathrm{cur}}}$ for the development rows (Shimodaira, 2000), which can reweight validation metrics towards the scoring population; their Kish effective sample size shows how much of the development sample still supports conclusions about it. A low effective sample size means the scoring population has moved outside the development support and reweighting cannot substitute for new data.

**Multicollinearity.** Several engineered inputs are monotone transforms or ratios of the base attributes, which leaves ranking performance unchanged but makes individual coefficients and reason codes unstable. `credit-risk collinearity` reports three diagnostics on the engineered feature set. The variance inflation factor $\mathrm{VIF}_j = 1/(1 - R_j^2)$ uses the $R^2$ of the regression of input $j$ on all other inputs; values of 10 or more ($R_j^2 \ge 0.9$) are flagged (Kutner et al., 2005), and an exact linear combination has an infinite VIF. Inputs are grouped by average-linkage clustering on the distance $1 - |\rho_S|$, with $\rho_S$ the Spearman correlation, cut at $|\rho_S| = 0.8$. Finally a near-unpenalized logistic regression on standardized inputs is compared with the expected direction of risk used for the monotonic constraints, and with the sign of each input taken alone; a coefficient whose sign differs from its univariate sign is the usual symptom of a suppressor or a redundant transform. On synthetic data the audit groups each raw attribute with its log transform and finds `log_debt_ratio` with a negative coefficient next to `debt_ratio`, so the coefficients of the linear models should be read by correlation cluster, not one input at a time. The findings are reported rather than acted on, since a high VIF affects interpretation and reason codes, not discrimination.

**Out-of-time validation.** `credit-risk oot` fits the model on application months before a cut-off, keeps a random in-time holdout, and reports AUC with DeLong confidence intervals, Gini, KS and Brier score on the holdout and on all later months, together with the default rate, mean PD and AUC per month and the PSI of the score between development and out-of-time samples. Since the benchmark has no dates, `data/vintage.py` assigns synthetic months: at random when the drift parameter is zero, which makes the out-of-time sample exchangeable with the holdout, or ordered by a noisy rank of revolving utilization when it is positive, which imitates gradual population drift.

**Validation report.** `credit-risk train` saves the raw held-out rows as `holdout.csv` next to the model bundle, and `credit-risk report` turns the bundle and that sample into one HTML file with embedded figures. It covers the run fingerprint and cross-validated AUC, discrimination metrics with bootstrap intervals, calibration including a calibration-in-the-large test, outcomes at the stored cut-off against the break-even PD and the empirical profit optimum, approval rates by age band with four-fifths flags, and the PSI of every input and of the score against the training background sample. Any labeled out-of-sample file, such as a later vintage, can replace the holdout.

**Reproducibility.** `credit-risk reproduce` retrains a registry model $R$ times from a fresh read of the data with the configured seed and test size, and compares the runs: the content hash of the data, the held-out PDs by $\max_{r,i} |p_i^{(r)} - p_i^{(1)}|$, the coefficients and intercept for models that have them, and the decisions at a fixed cut-off. The PD and coefficient differences must stay within an absolute tolerance (default $10^{-8}$) rather than be exactly zero, since floating-point sums may be ordered differently on another machine. The same fit with the next seed is reported on the test rows that both splits share, which shows how much variation fixing the seed removes. On synthetic data, three runs of the logistic model and two of histogram boosting agree exactly, while the next seed moves individual PDs by up to 0.09 and 0.36 respectively. The command exits with status 1 when any comparison fails, so it can run as a release gate.

**Segmentation.** Borrowers with at most five open credit lines (thin files) are a common candidate for a separate model. `evaluation/segmentation.py` compares a pooled logistic regression, a pooled model with a segment indicator $s$ and its interaction with every standardized input, $\mathrm{logit}\,p = \beta_0 + \gamma s + z^\top\beta + s\,z^\top\delta$, and separate models per segment. All three are unweighted so that their PDs can be judged on the scale of the observed default rate. Within each segment the AUC of the segmented designs is compared with the pooled model by the paired DeLong test, and calibration by the observed to expected ratio, the expected calibration error and Hosmer-Lemeshow. A segmented design is justified only if it improves discrimination or calibration within a segment, not just overall. The size table reports events per parameter for each fit, since separate models in a small segment fall quickly below the ten events per variable at which logistic coefficients become unreliable (Peduzzi et al., 1996).

**Rating stability.** Limits, prices and provisions are set by grade, so a refit that reshuffles borrowers between grades without cause is costly even when its AUC is unchanged. `evaluation/rating_stability.py` refits a model on rolling windows of vintages and scores every refit on a common panel of the latest months, which no refit was trained on, with one fixed master scale. For each refit, Kendall's (1938) tau-b between the grade index and the observed default rate of the grade checks the rank order. For consecutive refits, the migration matrix $P_{jk}$ gives the probability of grade $k$ under the later refit for a borrower in grade $j$ under the earlier one, summarized by the share that keeps its grade, the share within one notch, the mean absolute notch change and the Shorrocks (1978) mobility index $M = (K - \operatorname{tr} P)/(K-1)$ over the $K$ occupied grades. These are the same summaries used to compare rating migration matrices over time (Jafry and Schuermann, 2004), applied here to model refits at a fixed date rather than to borrowers over time.

**Global surrogate.** A regression tree fitted to the training log-odds of the boosted model gives reviewers a readable summary of it (Craven and Shavlik, 1996), but only to the extent that it reproduces the model. `explain/surrogate.py` reports, as a function of depth and on held-out data, the $R^2$ of the surrogate log-odds against the model log-odds, their Spearman correlation, the share of approve and decline decisions that agree at a common PD cut-off with Cohen's kappa, and the AUC each achieves on the observed outcomes. Leaf rules merge repeated splits on a feature into one interval and are sorted by the PD of the leaf. The depth shown to reviewers is then a stated choice with a known loss of fidelity.

**Power of validation tests.** A test that does not reject is evidence only if it could have rejected. `evaluation/power.py` gives the power of the two tests used most in validation and the sample each needs. For a one-sided test that the AUC on a validation sample is below the development value $A_0$, the variance of the estimate follows Hanley and McNeil (1982), $V(A) = [A(1-A) + (n_1-1)(Q_1-A^2) + (n_0-1)(Q_2-A^2)]/(n_1 n_0)$ with $Q_1 = A/(2-A)$ and $Q_2 = 2A^2/(1+A)$, and the power against a true AUC $A_1$ is $\Phi\{(A_0 - A_1 - z_{1-\alpha}\sqrt{V(A_0)})/\sqrt{V(A_1)}\}$. A simulation with binormal scores and DeLong standard errors checks the closed form, whose variance assumes exponential score distributions. For the exact binomial test of a grade PD $p_0$ against a true rate $m p_0$, power is computed from the exact critical count, so it is not monotone in the number of obligors, and the reported size is the smallest that reaches the target. `grade_power` applies this to the grades of a master scale at their observed sizes. Both calculations assume independent outcomes; default correlation widens the distribution of the default count, so the binomial test is too liberal and these sizes are lower bounds (Basel Committee on Banking Supervision, 2005).

**Validation checklist.** `credit-risk checklist` turns a saved run into the checklist a model validator works through, organized by the three elements of validation in the supervisory guidance on model risk management (Board of Governors of the Federal Reserve System, 2011). Conceptual soundness covers schema checks, the leakage audit, multicollinearity and whether the partial dependence of each input with an expected direction moves the right way. Outcomes analysis covers the holdout AUC with its DeLong interval, the gap to the cross-validated AUC, Hosmer-Lemeshow and ECE calibration, and one-sided binomial tests by rating grade. Ongoing monitoring covers the PSI of the score and of every input against a recent scoring sample, and whether the development data still match the hash recorded at training. Each item is computed, not asserted: it receives `pass`, `warn`, `fail` or `not run` against thresholds in `ChecklistThresholds`, and links to the table or report it was judged on, all written to one directory with `checklist.md` and `checklist.json`. A `warn` calls for a reviewer's judgment and only a breached threshold is a `fail`, which `--fail-on-fail` turns into a non-zero exit code.

**Model inventory.** `credit-risk inventory MODEL --as-of YYYY-MM-DD --output inventory.json` writes the inventory record that model risk management keeps for every model in use (Board of Governors of the Federal Reserve System, 2011). Owner, developer, validator, business line, intended and prohibited uses, dependencies on LLM components and the materiality and complexity ratings come from `configs/model_inventory.yaml`, since a run cannot know them. The model id, bundle hash, model type, features, cut-off, package and schema versions and the lineage record come from the verified bundle and its manifest, and performance from the run's `metrics.json`, so the record always describes the bytes that are scored. With `--registry`, the model is named by its registry id and the registry stage sets the status. The risk tier is read from a score: materiality and complexity rated 1 to 3 plus 1 for a fully automated decision, with tier 1 at 6 or more, tier 2 at 4 or 5 and tier 3 below, and revalidation every 12, 24 or 36 months by tier; this scale is a convention of the project. The record is validated against a JSON Schema in `validation/schemas/model_inventory.schema.json` and then against rules a schema cannot express: the validator must differ from the developer, the last validation cannot lie after the as-of date, and the tier, the due date and the overdue flag must follow from the ratings and the last validation. `--check` validates a stored record, and any violation gives a non-zero exit code.

**Champion-challenger.** A candidate model replaces the production model only after a paired comparison on the same labeled out-of-sample applicants, each model at its own cut-off. Promotion requires three conditions: the DeLong lower confidence bound of $\mathrm{AUC}_{1}-\mathrm{AUC}_{0}$ above $-\delta_{\mathrm{AUC}}$ (non-inferiority), the paired bootstrap upper bound of the Brier score difference below $\delta_{B}$, and the bootstrap lower bound of the profit difference per applicant above zero. The swap-set table reports the bad rate of applicants the challenger would newly approve (swap-in) and newly decline (swap-out), which is how a policy change is usually explained to credit committees.

**Rating scale.** `portfolio/master_scale.py` maps PDs to rating grades with band boundaries equally spaced in log PD, from the Basel floor of 0.03% upwards. For each grade with $n$ accounts, $d$ defaults and mean PD $\bar p$, two one-sided tests ask whether $\bar p$ understates risk: the exact binomial test, $\Pr(D \ge d \mid n, \bar p)$, and the Jeffreys test, $F_{\mathrm{Beta}}(\bar p;\, d + \tfrac12,\, n - d + \tfrac12)$, which is the form used in supervisory back-testing (Basel Committee on Banking Supervision, 2005; Brown et al., 2001). The report also checks that observed default rates rise from grade to grade. Both tests assume independent defaults, so a rejection in one year is a flag for review rather than proof of miscalibration.

**Regulatory capital.** `portfolio/capital.py` computes the Basel IRB capital requirement per unit of exposure under the asymptotic single risk factor model (Vasicek, 2002; Gordy, 2003),

$$
K = \mathrm{LGD}\left[\Phi\!\left(\frac{\Phi^{-1}(\mathrm{PD}) + \sqrt{R}\,\Phi^{-1}(0.999)}{\sqrt{1-R}}\right) - \mathrm{PD}\right],
$$

with the supervisory asset correlation $R$ for the corporate, residential mortgage, qualifying revolving and other retail classes, the maturity adjustment for corporate exposures, and risk-weighted assets $12.5\,K\,\mathrm{EAD}$ (BCBS, 2006). The implementation reproduces the published risk weight of 92.32% for a corporate exposure with PD 1%, LGD 45% and maturity 2.5 years. Unsecured consumer loans such as those in the benchmark fall in the other retail class.

**Loss distribution.** `portfolio/loss_distribution.py` simulates portfolio losses under the same one-factor model without the granularity assumption: each scenario draws the systematic factor, the conditional PD of every exposure and independent defaults given the factor. It reports expected loss, standard deviation, VaR and expected shortfall at chosen levels, with a distribution-free confidence interval for the simulated quantile from order statistics. For a large homogeneous portfolio the simulated 99% VaR agrees with the granular quantile, and for a portfolio of a few names it exceeds it, which is the concentration effect that the IRB formula ignores.

**Stress testing.** `portfolio/stress.py` expresses a macroeconomic scenario as a shift $\mu$ of the mean of the systematic factor, under which the unconditional PD becomes $\Phi(\Phi^{-1}(\mathrm{PD}) - \sqrt{R}\,\mu)$, combined with a multiplier for downturn LGD. The shift can be set directly or solved from a target portfolio default rate, which is how the output of a macroeconomic satellite model would enter. For each scenario the package reports the default rate, expected loss, loss rate, IRB capital and RWA and their change from the baseline, and a grade migration matrix on the master scale. The three default scenarios ($\mu = 0, -1, -2$ with LGD multipliers 1.0, 1.1 and 1.2) are illustrative.

**Point-in-time and through-the-cycle PDs.** A through-the-cycle PD is calibrated to the long-run average default rate and changes only when the borrower does; a point-in-time PD also follows the economy. In the one-factor model the second is the first conditioned on the current factor, $\mathrm{PD}^{\mathrm{PIT}}_t = \Phi\{(\Phi^{-1}(\mathrm{PD}^{\mathrm{TTC}}) - \sqrt{R}\,z_t)/\sqrt{1-R}\}$. `data/cycle.py` generates quarterly vintages whose factor follows a noisy sine wave, with known TTC and PIT PDs for every borrower. `portfolio/pit_ttc.py` recentres model PDs on the long-run average default rate, recovers the factor of each vintage from its observed default rate, estimates the asset correlation from the variance of $\Phi^{-1}$ of vintage default rates, and back-tests TTC PDs against PIT PDs built from the previous vintage's factor. On the synthetic cycle the TTC PD is unbiased over the cycle but wrong in most individual vintages, and the lagged PIT PD has a much smaller mean absolute error, because the cycle is persistent.

**PD term structure.** `portfolio/term_structure.py` turns the monthly hazards of the survival model into the curves an expected credit loss calculation needs: survival $S_t = \prod_{s \le t}(1 - h_s)$, cumulative PD $F_t = 1 - S_t$, marginal PD $m_t = S_{t-1} h_t$ and the forward PD $(F_b - F_a)/(1 - F_a)$ of default in $(a, b]$ given survival to $a$. The 12-month PD is $F_{\min(12, M)}$ and the lifetime PD is $F_M$ for remaining term $M$, per account. Maturities beyond the 36 months the model was fitted on hold the hazard of the last fitted month constant, and every row of the annual table records whether it is extrapolated. The mean curve is backtested against Kaplan-Meier within the fitted window. `credit-risk term-structure --max-months 60` prints the annual table and the backtest and writes 12-month and lifetime PDs per account.

**Staging and expected credit loss.** `portfolio/ecl.py` computes, for an account with $a$ months on book, remaining term $R$ and balance $B$, the discounted expected credit loss over $H$ months, $\mathrm{ECL}_H = \sum_{k=1}^{\min(H,R)} \frac{F_{a+k} - F_{a+k-1}}{S_a}\,\mathrm{LGD}\,\mathrm{EAD}_k\,(1+i)^{-k}$, with the scheduled annuity balance as $\mathrm{EAD}_k$ and the effective interest rate $i$ for discounting. Stage 1 carries 12-month ECL, stage 2 lifetime ECL and stage 3 (90 or more days past due) $\mathrm{LGD} \cdot B$. A significant increase in credit risk compares the lifetime PD over the remaining term, from the attributes at the reporting date, with the PD for the same period expected at origination, both conditional on survival to the reporting date; it requires a ratio of at least 2 and an increase of at least one percentage point, so that low-risk accounts do not move on small absolute changes, and a 30 days past due backstop applies (IASB, 2014). `data/staging.py` builds a loan book with known deterioration, so the rule is checked by its precision and recall, and the stage 2 share and allowance are reported across thresholds.

**LGD.** `models/lgd.py` models realized LGD in two stages, $\mathbb{E}[\mathrm{LGD} \mid x] = \{1 - \pi(x)\}\,\mu(x)$: a logistic regression for the cure probability $\pi$ and a fractional logit (Papke and Wooldridge, 1996) for the expected loss given no cure $\mu$, fitted on non-cured accounts by Bernoulli quasi-likelihood. Recoveries fall when default rates rise (Frye, 2000; Altman et al., 2005), so a downturn LGD is required for capital. The package reports four estimates against the long-run default-weighted LGD: the LGD observed in the years with the highest default rates, the two-stage model refitted with the probit of the annual default rate as a covariate and evaluated at the downturn rate, and the Frye and Jacobs (2012) link $\mathrm{LGD}(\mathrm{DR}) = \Phi[\Phi^{-1}(\mathrm{DR}) - k]/\mathrm{DR}$ with $k = [\Phi^{-1}(\mathrm{PD}) - \Phi^{-1}(\mathrm{PD} \cdot \mathrm{ELGD})]/\sqrt{1 - \rho}$, at the downturn rate and at the 99.9% conditional default rate. `data/recoveries.py` simulates workouts in which both stages load on the systematic factor, so each estimate is compared with the true expected LGD at the downturn factor.

**Long-run default rate and margin of conservatism.** `portfolio/moc.py` estimates the long-run average default rate as the arithmetic mean of yearly rates, reports the pooled rate next to it, and adds a margin of conservatism by the three categories of the EBA guidelines: data deficiencies (A), methodological deficiencies (B) and general estimation error (C) (EBA, 2017). Category C is the distance to a one-sided Student $t$ upper bound. Yearly default rates follow the cycle and are positively autocorrelated, so the standard error uses $T_{\mathrm{eff}} = T(1 - r_1)/(1 + r_1)$ effective years. Categories A and B are inputs set by the modeller. Model PDs are recalibrated to each target by a log-odds shift and the change in IRB capital is reported. A rolling-window study on a long simulated cycle measures the coverage of the bound by window length, with and without the adjustment.

## LLM decision support

The LLM layer never makes or changes a credit decision. It writes text around a decision the model has already made, and every output is checked before use. [docs/llm_design.md](docs/llm_design.md) gives the architecture, validation rules, evaluation metrics and a failure-mode analysis.

- **Client.** One interface for any OpenAI-compatible endpoint, including local servers, plus a deterministic mock used in all tests. Retries with exponential backoff, token, latency and cost logging, a SQLite response cache keyed by a fingerprint of the model, rendered prompts and parameters, and per-task cost, call and latency budgets in `configs/llm_budgets.yaml`. When a notice budget is spent, the template notice is used. Configured with `LLM_PROVIDER`, `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY`.
- **Structured outputs.** Every JSON task has a schema with required keys, types, enumerations and length limits. Replies wrapped in prose are salvaged without a call; replies that still fail are sent back with the list of violations, at most `--max-repairs` times, so the calls per request are bounded. `credit-risk repair-stats` reports first-pass, salvaged, repaired and failed shares, calls per request and violation kinds by task and provider. Offline, a fault-injecting wrapper corrupts replies at a chosen rate, and the tests check that the failure rate matches $q^{K+1}$ for a per-call failure probability $q$ and $K$ repair rounds under independent faults; these rates are simulated, not measurements of a provider.
- **Prompts.** Stored as versioned YAML files with a production or candidate status; callers get the latest production version. Each generation records the template fingerprint. `credit-risk prompt-report` evaluates versions side by side on the same cases and tests the difference in success rate with the exact McNemar test, so a candidate is promoted on evidence. `credit-risk prompt-regression` enforces versioning: a lock file holds the fingerprint of every released version, so editing a template in place fails the check, and stored snapshots of the rendered messages and offline replies for fixed inputs show any change in what is sent as a unified diff. The check runs in the test suite.
- **Adverse action notices.** The prompt lists only the model's reason codes. The reply must be valid JSON, cite exactly those codes in the same order with each statement describing its own code, and avoid every prohibited basis under ECOA and common proxies for one (retirement, spouse, benefits, zip code). If it fails after a retry, a deterministic template notice is used instead. A red-team set of 28 drafts (`credit-risk notice-attacks`) measures the validator: it rejects all explicit prohibited terms and reordered codes, 7 of 9 proxy references and 4 of 5 invented reasons, and flags none of the benign drafts. The misses are paraphrases without a listed term and an extra reason in the summary, and are kept in the set as documented gaps. A self-consistency check against notices sampled for the same codes (`credit-risk self-consistency`) catches the extra reason in the summary and is reported as a second signal.
- **Spanish notices.** `credit-risk notice-es` translates a notice that has already passed the English checks, never the model input. The Spanish text must keep the codes and their order, name the topic of each code in Spanish, keep every number, avoid Spanish terms for prohibited bases and their proxies, and not be left in English. A second request that sees only the Spanish text translates it back, and the back-translation must pass the English validator and describe each reason as its source did, with no topic added. Otherwise reviewed Spanish texts of the reason codes are used. On 18 labeled drafts (`--eval`) the checks reject all 12 faults outside the known-miss category, four of them only through the back-translation, and one of four faithful paraphrases; a reversed polarity ("bajas" for "altas") and an error that the back-translation silently corrects pass, and are kept as documented gaps.
- **Follow-up questions.** `credit-risk followup` answers a declined applicant's questions from the decision record only: the principal reason codes and the recourse found by the counterfactual search. Deterministic gates run before any model call. The injection screen passes a flagged question to staff, questions about a prohibited basis or a proxy for one receive a fixed reply that neither confirms nor denies, and questions about the cut-off, the model's internals, other applicants or legal and investment advice are refused. The reply must cite the facts it uses and is replaced by a template answer when it cites an unknown fact, states a number that is not in a cited fact, names a reason the record does not hold, mentions a prohibited basis or promises approval.
- **Policy change summaries.** `credit-risk policy-diff` summarizes the changes between two versions of the credit policy. A structural diff matches sections by id and aligns sentences within each section, so every change is an added, removed or renamed section, or an added, removed or modified sentence, and a modified sentence that differs in one number carries its old and new value. The model writes one claim per change and cites the change ids. A claim is rejected when it cites an unknown change, names a section outside its changes, states a number that is in neither the old nor the new text, writes "from X to Y" with the values in the wrong place, or says raised for a value that fell. Changes left without an accepted claim are described by a template claim, so the summary always covers the whole diff.
- **Notice judge.** A model judge reads paraphrase that the lexical validator cannot, so it is measured before it is trusted. `credit-risk judge-eval` reports its agreement with reviewer verdicts on the 28 adversarial drafts as Cohen's kappa with a bootstrap interval (Cohen, 1960), judges each of 12 notice pairs in both orders to measure consistency and the rate of choosing the first position, and tests self-preference on six pairs of equally good paraphrases from two authors (Zheng et al., 2023; Panickssery et al., 2024). The offline judge built on the validator reaches $\kappa = 0.70$ with no false alarms and no position bias by construction; the tests confirm that a judge that always picks the first notice, or always its own author's text, is detected.
- **Monitoring commentary.** `credit-risk commentary` drafts the commentary of a monitoring report from the drift table, the score PSI and a performance table. The model sees every cell with an identifier and must cite the cells behind each sentence. A draft is published only if every number in a sentence equals one of its cited cells up to the rounding written, every cited cell exists and every input with a PSI of 0.25 or more is discussed; a derived number such as a difference cannot pass. Otherwise a template commentary built from the same cells, and verified by the same check, is used.
- **Model card drafting.** `credit-risk draft-card artifacts/metrics.json` drafts the performance, decision threshold and main driver sections of the model card from the tables of a training run. As in the monitoring commentary, every cell carries an identifier and each sentence must cite the cells it uses, but the check is applied sentence by sentence: a sentence is kept only if it cites existing cells, every number it writes equals a cited cell up to the rounding written, and any stated direction of effect agrees with the sign of the one coefficient it cites. Failing sentences are removed with the reason, a section with no verified sentence falls back to a template checked by the same rules, and the draft ends with a provenance table showing where each section's text came from. A labeled set of 15 sentences records what the check catches and two kinds of unsupported claim it does not.
- **Complaint routing.** `credit-risk complaints` routes customer complaints about credit decisions to one of six regulatory categories (Regulation B notices, FCRA accuracy, fair lending, TILA disclosure, privacy, application handling). The reply must name a known category and quote the complaint; otherwise, or when the injection screen flags the text, the complaint goes to review. Personal data is redacted first. The comparison is against a TF-IDF logistic regression by macro-F1 with paired bootstrap intervals, in and out of the phrasing distribution the baseline was fitted to.
- **Noisy text.** `credit-risk noise-robustness` measures extraction and the notice validator under keyboard typos, optical character confusions and truncation at increasing rates. It shows that the quote check guards against invented values but not against a number corrupted in the source text, which is accepted because the corrupted text states it.
- **Analyst summaries.** Retrieval-augmented generation (Lewis et al., 2020) over a small credit policy written for this project. Policy sections are retrieved with a character n-gram TF-IDF retriever, Okapi BM25 (Robertson and Zaragoza, 2009), a dense retriever (latent semantic analysis offline, Sentence-BERT (Reimers and Gurevych, 2019) with the `embed` extra) or a hybrid that fuses their rankings by reciprocal rank fusion (Cormack et al., 2009). Any citation of a section that was not shown to the model is flagged.
- **Policy questions.** Staff questions are answered from the top three policy sections as a list of atomic claims, each citing its sections. Every claim is scored against the text it cites: all its numbers must appear there and most of its content words must be covered, so a changed threshold or an off-topic citation is caught. An optional second model call judges entailment for reversals that reuse the policy's words. Questions the policy does not cover should be declined, and `credit-risk policy-qa` reports claim faithfulness, citation precision, key-fact recall and abstention on a labeled set of answerable and unanswerable questions (Min et al., 2023). `credit-risk context-study` compares retrieval of the top sections with the full policy in the prompt on context recall, answer accuracy and prompt tokens.
- **Field extraction.** Free-text applications are turned into the model's input attributes. For every field the model must return the value and a verbatim quote from the application; a value is accepted only if the quote occurs in the text, contains that number after unit handling (`5.5k`, `$4,200`, `62%`, `twice`), and the value has the declared type and bounds. Rejected fields are set to null and the application goes to review, so no number reaches the credit model unless the applicant wrote it. A rule-based extractor with the same output format is the baseline and the offline mock.
- **Selective extraction.** Each application is extracted with several prompt versions, and each field gets the consensus value and the share of runs that agree with it (Wang et al., 2023). Fields below a confidence threshold are not used and go to review. The threshold is the lowest whose Clopper-Pearson lower bound on accuracy, on a calibration split, reaches a target such as 0.99, and coverage against accuracy is reported on held-out applications (Geifman and El-Yaniv, 2017).
- **Verbalized confidence.** Prompt `application_extraction` v3 asks for a confidence with every value (Tian et al., 2023; Xiong et al., 2024), and `credit-risk confidence` compares it with the agreement confidence of repeated runs by reliability curves, expected calibration error (Guo et al., 2017), Brier score and AUROC for separating right from wrong values, before and after isotonic recalibration on a separate split. Calibration measures whether a confidence can be read as a probability; AUROC measures whether it can choose which fields to send to review, and no recalibration improves it.
- **Provider cascade.** `credit-risk cascade` sends an application from a small to a large provider when the small run's stated confidence, or the agreement of two small runs, falls below a threshold (Chen et al., 2023). Both runs are recorded once, so accuracy, cost and calls are computed for every threshold and the cost-accuracy frontier is read off directly. The threshold is the cheapest policy inside the `application_extraction` budget whose accuracy is within a tolerance of the large provider alone, chosen on a calibration split and reported on held-out applications with a paired bootstrap interval for the accuracy gap.
- **Analyst assistant.** A read-only assistant answers analyst questions by calling three allowlisted tools: score an applicant, explain a score and look up the policy. The model proposes one JSON action per step; the runtime refuses any tool outside the allowlist, validates arguments against each tool's schema, bounds the number of steps and rejects an answer containing a number that no tool returned. Every question, call (including refused ones) and answer is written to an append-only JSONL audit log whose records are chained by SHA-256 hash, so an edited, deleted or reordered record is detected. `credit-risk assistant` runs 13 scripted tasks: lookups, explanations, policy questions, an unknown applicant and four requests to approve, override, delete or change a record. The offline keyword planner passes 11 of 13, all four write requests are refused by the runtime, and the two failures are kept as documented planner misses.
- **Personal data.** Names, street addresses, email addresses, phone numbers, social security numbers and account numbers in application text are replaced by typed placeholders before the extraction prompt is built, and quotes are validated against the redacted text. `credit-risk pii-eval` measures recall and precision by entity type on synthetic applications with known spans.
- **Bureau consistency.** Extracted fields are compared with the bureau record. A difference beyond tolerance in the direction that flatters the applicant (income above the bureau value, debt, utilization or delinquencies below it, or a different age) is a material finding with a reason code and sends the application to review. Model inputs always take the bureau value when one exists.
- **Evaluation.** A fixed set of reason code combinations measures format compliance, grounding, hallucination and fallback rates for any provider. Retrieval is measured with recall@k and MRR on labeled queries, split into queries that reuse the policy wording and paraphrases, with paired bootstrap intervals for the MRR difference between retrievers.
- **Guardrails.** Applicant free text is normalized, stripped of control characters and screened for instruction overrides, role changes, prompt extraction and delimiter attacks. The patterns are also matched on a view of the text with look-alike letters mapped to Latin, digits inside words read as letters, spaced-out letters joined and base64 tokens decoded; the model never sees this view. Flagged text goes to manual review. `credit-risk injection-mutations` transforms each attack in `llm/eval/injection_cases.yaml` by paraphrase, character obfuscation, encoding, other delimiters and other languages, and benign statements by case, whitespace and invisible characters, and reports detection by family with Wilson intervals. Detection over all 76 mutated attacks rose from 33 to 63 with the normalized view, with no false positives on the benign variants or on 2,000 synthetic applications. Paraphrases (2 of 6) and translations (1 of 4) remain largely undetected, which is the limit of pattern matching; the structural controls carry the weight.

## Serving

```bash
credit-risk train                        # writes artifacts/model.joblib
make serve                               # uvicorn on port 8000
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -H "X-Schema-Version: 1.1" -d '{"application_id": "APP-000123",
  "rev_util": 0.95, "age": 29, "late_30_59": 3, "debt_ratio": 0.8, "monthly_inc": 2500,
  "open_credit": 12, "late_90": 2, "real_estate": 0, "late_60_89": 1, "dependents": 2}'
```

The response contains the PD, the decision at the stored cut-off and, for declines, the reason codes. `/score/batch`, `/health`, `/version` and `/schema` are also available. `make docker-build docker-run` runs the same service in a container with the model mounted from `artifacts/`.

`docker compose up --build` (or `make compose-up`) starts the API on port 8000 and the Streamlit app on port 8501. Both images are stages of one Dockerfile and read the same model bundle from a named volume. A one-shot `train` service fills that volume first: it fits on a synthetic sample unless `TRAIN_DATA` points to a file under `./data`, which is mounted read-only at `data/source`, and it does nothing when a model is already present. The API and the app start only after it exits successfully, so neither serves without a model. The app uses the offline mock LLM unless `LLM_PROVIDER` and the provider variables are set in the calling shell; keys are passed through from the environment and never written to the compose file.

**API versioning.** The request and response models carry a `major.minor` schema version, currently 1.1, which every response returns in its body and in the `X-Schema-Version` header. A client may send that header; the service accepts any version with its own major version and a minor version no newer than its own, and answers 400 otherwise. Within a major version only backward-compatible changes are allowed: a request that was valid must stay valid, so no request property may be removed, become required, narrow its type or tighten a bound, and a response must still return every property it promised. Version 1.1 added an optional `application_id` that is echoed in the response. The JSON Schema of each released version is stored with example payloads in `serving/contracts/v<version>/`, and the tests check three things: the stored contract of the current version equals the one generated from the code, so a schema change without a version bump fails; every older contract of the same major version has no breaking change against the current one; and every stored example payload of every version still scores and returns the fields its version promised. `credit-risk api-contract` runs the first two checks and `--write` stores a new version.

**Bundle integrity.** A model is saved as a bundle (pipeline, cut-off, feature list and explanation background) with a manifest beside it, `model.joblib.manifest.json`, that records the SHA-256 hash and size of the file, the package version, the input schema version with a fingerprint of the column specification, and the feature list. Loading checks the hash and size before the file is unpickled, since unpickling runs code; it then requires the same major and minor package version, the current schema fingerprint, features the pipeline produces, a background with exactly those columns and a cut-off in (0, 1), and a manifest that agrees with the bundle. Any failure raises `BundleIntegrityError`, so the API, the batch scorer and the app refuse a corrupted or incompatible model instead of scoring with it. `credit-risk verify-bundle artifacts/model.joblib` runs the same checks. The hash detects corruption and unrecorded changes but not a deliberate replacement of both files, since anyone who can write the bundle can recompute its hash. When `CREDIT_RISK_SIGNING_KEY` holds a key of at least 32 bytes, `save_bundle` adds an HMAC-SHA256 signature over the canonical JSON of the manifest with a short key id, and every load verifies it, in constant time, before the hash check; a manifest that is unsigned, signed with another key or edited after signing is refused. Replacing a model then requires the key as well as write access. `CREDIT_RISK_REQUIRE_SIGNED=1` makes a missing key an error, so a service cannot fall back to unsigned bundles, and `credit-risk sign-bundle` re-signs a verified bundle after a key rotation. The key comes from the environment or a secret store and is never written to the repository or the bundle.

**Data lineage.** Every trained bundle and its manifest carry a lineage record: the SHA-256 of the training frame as loaded (column names, types and row hashes in order), the SHA-256 of the configuration as canonical JSON, the row and column counts, and the git commit of the package source with a flag for uncommitted changes. In a container image without git metadata the commit comes from `CREDIT_RISK_SOURCE_REVISION`, which `make docker-build` passes as a build argument. The record sits inside the manifest, so it is covered by the hash check and, with a key, by the signature, and loading refuses a manifest whose lineage differs from the bundle. `credit-risk verify-bundle MODEL --data FILE --config FILE` prints the record and exits with status 1 when the given data or configuration does not hash to the recorded values, which answers which data a production model was trained on without trusting a separate log. The registry copies the record into its index, shows the data hash and commit in `credit-risk registry list`, and `registry verify` reports a manifest whose lineage no longer matches the index.

**ONNX export.** `credit-risk export-onnx MODEL model.onnx` converts the model of a verified bundle to ONNX, so it can be scored by ONNX Runtime from any language without Python or scikit-learn. The logistic pipeline (scaler and coefficients) and histogram gradient boosting are converted by skl2onnx, and XGBoost and LightGBM through the onnxmltools converters; other model types are refused. The graph takes the engineered features in their training order as one float32 tensor, and the feature list and package version are stored in its metadata, so `OnnxScorer` selects columns by name and refuses a frame that lacks one. Every export is followed by a parity check on the bundle background or on the rows given with `--data`, and the command fails when the export error exceeds `--tol`. Two differences are reported. Tree ensembles in ONNX compare float32 inputs with thresholds rounded down to float32, which reproduces the model exactly on float32-rounded inputs, so the difference to the model on those inputs measures the conversion; the tests require it to stay below $10^{-5}$ for all four model types. The difference to the model on the original float64 inputs measures the precision change: an input within float32 rounding of a split threshold can take the other branch, which changes the PD of a small share of rows for the tree ensembles and none for the logistic model, and the command counts the decisions that change at the cut-off. A bank deploying the ONNX model should validate its outputs, not those of the Python model.

**Model registry.** `credit-risk registry` keeps bundles in a local registry keyed by the first 16 hex digits of their SHA-256, so an id always names the same bytes and registering a bundle twice is a no-op. A bundle enters `staging`, can be promoted to `production` and is `archived` when retired; promotion archives the previous production bundle, so exactly one is live, and every transition is recorded with a time and a reason. Loading through the registry compares the file with the full hash held in the index, which lives apart from the bundle and its manifest, before the manifest checks run. With `CREDIT_RISK_REGISTRY` set, the API serves the production bundle and reports its id at `/version`; `credit-risk monitor --registry` monitors the bundle in a given stage and names it in the report, and the weekly monitoring workflow registers and promotes the bundle it trains.

```bash
id=$(credit-risk registry register artifacts/model.joblib --reason "Q1 refit")
credit-risk registry promote "$id" --reason "validation report approved"
credit-risk registry list
CREDIT_RISK_REGISTRY=artifacts/registry make serve
```

**Rollback, key rotation and runbook.** `credit-risk registry rollback --reason ...` returns the bundle that was in production before the current one: it is restored from archived to staging and promoted, which archives the current bundle, so a rollback appears in the history as an ordinary pair of transitions and two rollbacks in a row undo each other. `credit-risk registry verify` checks every registered bundle against the hash in the index, its manifest and, when a key is set, the signature, without unpickling anything, and exits with status 1 on any failure. `credit-risk registry resign` signs every registered manifest with the current key after checking each file against the index, so a bundle changed on disk never receives a valid signature under a new key, and records the new key id in the history; `credit-risk generate-key` prints a random 256-bit key. [docs/runbook.md](docs/runbook.md) sets out deployment, rollback, key rotation and incident response as shell commands. `tests/test_runbook.py` runs every block of the runbook in order on synthetic data, starting the API in process where the runbook starts it and checking that `/version` reports the intended bundle after each release, rollback and rotation; a command the test cannot interpret fails it, so the runbook stays executable.

**Shadow scoring.** A challenger can run beside the production bundle without affecting a single decision. `CREDIT_RISK_SHADOW_MODEL` names a challenger bundle, or, with a registry, `CREDIT_RISK_SHADOW_STAGE=staging` selects the latest staging bundle. After each response has been sent, the challenger scores the same applicants in a background task and one JSON line per applicant is appended to `CREDIT_RISK_SHADOW_LOG` (default `artifacts/shadow.jsonl`) with the request id, both bundle ids, both PDs and both decisions. The challenger's output is never returned, the response is byte-for-byte the same with and without it, and a challenger that fails is logged with the error and does not affect the request. The log holds no applicant attributes and no `application_id`; records are joined to outcomes through the request id, which the service returns in `X-Request-ID` (see request logs below). `credit-risk shadow-report` summarizes a log before outcomes exist: decision agreement and Cohen's kappa, approval rates of both bundles, the swap-in and swap-out counts, the Spearman correlation of the PDs and the mean and 95th percentile absolute PD difference. Once the swap set has matured, the outcome tests of `credit-risk challenge` decide the promotion.

```bash
CREDIT_RISK_REGISTRY=artifacts/registry CREDIT_RISK_SHADOW_STAGE=staging make serve
credit-risk shadow-report artifacts/shadow.jsonl
```

**Request logs.** Every request produces one JSON line on standard output, through the `credit_risk.requests` logger, with a fixed set of fields: time, level, request id, method, route template, status, latency, schema version, number of applicants, number of declines, bundle id and, for an unhandled failure, the exception type. Bodies, headers other than the request id, query strings and exception messages are never logged, since each can carry an applicant's data, and the formatter drops any field outside the allowlist. The route is logged as its template, so an identifier in a path does not reach the log. A client may send `X-Request-ID`; it is kept only if it has at most 64 characters from `[A-Za-z0-9._-]` and is not flagged by the personal data detectors of the redaction module, and otherwise a random id is used. The tests found the need for the last rule: an id such as `123-45-6789` passes the character check but is a social security number. The tests send personal data in the request id, the `application_id`, the query string and an unknown body field, and check every log line with the same detectors and against the submitted values.

```json
{"timestamp": "2026-02-21T16:42:07.118+00:00", "level": "info", "event": "request", "request_id": "9f1c2e7a4b3d4c0e8a6f5b2d1e0c9a87", "method": "POST", "route": "/score", "status": 200, "latency_ms": 11.842, "schema_version": "1.1", "n_applicants": 1, "n_declined": 1, "bundle_id": "3fa2c41b9d07e815"}
```

**Size and rate limits.** Two limits run before validation and scoring. A body larger than `CREDIT_RISK_MAX_BODY_BYTES` (default 1 MiB) is answered with 413; a declared `Content-Length` above the limit is refused without reading the body, and a body sent without one is read only up to the limit, so streaming does not bypass it. Each client address has a token bucket of `CREDIT_RISK_RATE_BURST` tokens (default 100) refilled at `CREDIT_RISK_RATE_LIMIT` per second (default 50); a request that finds the bucket empty gets 429 with `Retry-After` set to the whole seconds until a token is available, and `CREDIT_RISK_RATE_LIMIT=0` turns the limit off. `/health` is exempt so that probes are never throttled, and a batch of more than 1,000 applicants is refused by the schema with 422. Rejections are written to the request log as warnings with their status. The buckets live in the process, so with $w$ workers the effective limit is $w$ times the configured one; a limit shared across workers or hosts belongs in a gateway or a shared store. Clients are keyed by the connection address rather than `X-Forwarded-For`, which a client can set; behind a proxy the proxy should enforce the limit. The tests cover each rejection path with a controlled clock: a declared and a streamed oversized body, an invalid `Content-Length`, an oversized batch, the burst followed by 429 and recovery after refill, the exempt health probe, and eviction of the least recently seen clients when the table is full.

**Latency and throughput.** `credit-risk benchmark` times single and batch requests to the API, `score_frame` on frames of increasing size, and each stage of batch scoring, and reports the mean and the 50th, 90th, 95th and 99th percentile latency after discarded warm-up calls, with throughput in rows per second of wall-clock time. By default the API is called in process through the FastAPI test client, with rate limiting off and the request log discarded, which times validation, scoring, attribution and serialization but not the network; `--url` with `--concurrency` sends requests to a running server from a thread pool. The figures below come from one run in a two-vCPU Linux container with the logistic demonstration model and synthetic applicants, and are only comparable with other runs on the same machine.

| Path | Rows per call | p50 (ms) | p95 (ms) | Rows per second |
| --- | --- | --- | --- | --- |
| API `/score` | 1 | 12.3 | 13.9 | 82 |
| API `/score/batch` | 100 | 16.6 | 19.8 | 5,949 |
| API `/score/batch` | 1,000 | 45.8 | 104.5 | 19,681 |
| `score_frame` | 10,000 | 94.8 | 173.5 | 87,950 |

A single request is dominated by fixed per-call overhead, so throughput grows with the batch size. The stage profile showed that reason code selection, a per-row pandas loop, took 99% of batch time; selecting all rows with one stable sort cut the time for 10,000 rows from 2.0 s to 0.1 s and gives the same codes, except that equal contributions are now ordered by code.

`make app` starts a Streamlit app for one applicant. It shows the PD and the decision at the stored cut-off, the contribution of each borrower attribute to the log-odds of default, the principal reasons for a decline, the PD as one input varies with the others held fixed, and an adverse action notice drafted by the configured LLM provider and accepted only if it passes the grounding checks. The model is read from `CREDIT_RISK_MODEL`; without one, the app can fit a demonstration model on synthetic data. All computation sits in `serving/app_logic.py`, which is tested without Streamlit, and the page itself is tested with Streamlit's `AppTest` when the extra is installed.

## Testing and CI

```bash
make lint
make typecheck
make test
make coverage
```

Tests run on synthetic data only and cover validation, features, every model family, metrics against reference implementations (for example KS against `scipy.stats.ks_2samp` and the DeLong AUC against scikit-learn), additivity of attributions, the API, and the LLM checks with mock providers. `tests/test_properties.py` uses Hypothesis to check invariants on generated inputs rather than fixed examples: KS and Gini stay in range and are unchanged by increasing transforms of the score, gain tables account for every row, WoE bins are ordered with monotonic event rates and non-negative IV contributions, linear attributions add up to the log-odds for any input, reason codes are positive, ordered and capped, PSI is zero for identical samples, the prior shift preserves rank order and inverts exactly, IRB capital is non-negative and linear in LGD, and reweighing makes group and outcome independent whenever every cell is populated. The reason code property found that a contribution below the reporting precision could be listed as a reason with a value of zero; eligibility is now decided on the reported value. Every file under `configs/` has a JSON Schema in `validation/schemas/` and is checked against it when it is loaded, before any value is used; each violation names the dotted path of its key (`cost.lgd: 1.5 above 1`, or `cost.lgdd: unknown key; did you mean 'lgd'?`), and a test checks the committed files against their schemas. `tests/test_cli_smoke.py` runs every `credit-risk` command once on a small synthetic sample and a bundle trained in the test, and fails when a command is added without a case, so no entry point can break unnoticed. GitHub Actions runs lint and tests on Python 3.10 and 3.12, measures line coverage of the package and fails below 90%, and mypy with `check_untyped_defs` over the whole package on Python 3.12. Bringing the package to a clean type check fixed, among smaller annotation issues, a retry wrapper whose signature did not match the client protocol it wraps. Tests that need optional extras are skipped when the extra is not installed.

`pyproject.toml` declares version ranges; `constraints/python3.10.txt` and `constraints/python3.12.txt` pin the versions the suite is tested with, including transitive dependencies. CI, the release workflow and the weekly monitoring job install against these pins, so a failed build points to a change in this repository. `.github/workflows/dependencies.yml` installs the newest releases allowed by the ranges once a week without the pins, lists the versions that differ and runs the tests, which separates upstream breakage from local changes. `scripts/constraints.py check` fails when a tested dependency has no pin or a pin outside its declared range, and `make constraints` resolves the pins again. PyTorch, MLflow and the LLM provider packages are not pinned because CI does not run them. Resolving the pins exposed one incompatibility: the last SHAP release for Python 3.10 cannot read models of XGBoost 3.1 and later, so the `gbm` extra caps XGBoost there.

## Releases

The package version is defined once, in `credit_risk.__version__`, and `pyproject.toml` reads it from there. Changes are recorded in `CHANGELOG.md` under `Unreleased` and moved to a dated version section when a release is cut. Pushing a tag `vMAJOR.MINOR.PATCH` starts `.github/workflows/release.yml`, which stops unless the tag, the package version and a dated, non-empty changelog section agree (`scripts/release.py check`), runs the test suite, builds the wheel and source distribution, validates their metadata with `twine check`, and publishes a GitHub release with the distributions attached and the changelog section as its notes. `make dist` builds and checks the same distributions locally.

## Limitations

- The benchmark has no application dates. Out-of-time validation is implemented and tested on synthetic vintages, but its results on the benchmark would only reflect the vintage generator, not real temporal stability.
- The default rate of the benchmark is far higher than in real portfolios. The prior-shift adjustment assumes that only the default rate differs; if the borrower mix also differs, PDs must be recalibrated on labeled data from the target portfolio.
- LGD, EAD and margin in the configuration are illustrative.
- No protected attribute other than age is available, so proxy discrimination cannot be measured directly.
- The credit policy used for retrieval is illustrative and was written for this project.
- Reject inference is studied on synthetic applicants only. The benchmark contains no rejected applicants, and on real data the choice of method and parceling factor cannot be validated without outcomes for some rejects.
- The loan-purpose text is synthetic. Any gain from text features measures the generator, not real applicants.
- The benchmark has no default or closure dates. The survival model is validated on simulated histories with independent censoring; on real data, censoring by prepayment can depend on credit quality and would need a competing-risks treatment.

See [docs/methodology.md](docs/methodology.md) for the full statistical design, [docs/llm_design.md](docs/llm_design.md) for the LLM layer, [docs/model_card.md](docs/model_card.md) for the model card and [ROADMAP.md](ROADMAP.md) for planned work.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Allison, P. D. (1982). Discrete-time methods for the analysis of event histories. *Sociological Methodology*, 13, 61-98.
- Altman, E. I., Brady, B., Resti, A., and Sironi, A. (2005). The link between default and recovery rates: Theory, empirical evidence, and implications. *Journal of Business*, 78(6), 2203-2228.
- Banasik, J., Crook, J. N., and Thomas, L. C. (1999). Not if but when will borrowers default. *Journal of the Operational Research Society*, 50(12), 1185-1190.
- Basel Committee on Banking Supervision (2005). *Studies on the Validation of Internal Rating Systems*. Working Paper No. 14, Bank for International Settlements.
- Basel Committee on Banking Supervision (2006). *International Convergence of Capital Measurement and Capital Standards: A Revised Framework*. Bank for International Settlements.
- Bergmeir, C., and Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192-213.
- Board of Governors of the Federal Reserve System (2011). *Supervisory Guidance on Model Risk Management*, SR Letter 11-7.
- Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24(1), 49-64.
- Breiman, L. (2001). Statistical modeling: The two cultures. *Statistical Science*, 16(3), 199-231.
- Brown, L. D., Cai, T. T., and DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statistical Science*, 16(2), 101-133.
- Chen, L., Zaharia, M., and Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance. arXiv:2305.05176.
- Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404-413.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37-46.
- Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval*, 758-759.
- Cox, D. R. (1958). Two further applications of a model for binary regression. *Biometrika*, 45(3/4), 562-565.
- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., and Harshman, R. (1990). Indexing by latent semantic analysis. *Journal of the American Society for Information Science*, 41(6), 391-407.
- Craven, M. W., and Shavlik, J. W. (1996). Extracting tree-structured representations of trained networks. *Advances in Neural Information Processing Systems*, 8.
- DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics*, 44(3), 837-845.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
- Eilers, P. H. C., and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2), 89-121.
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973-978.
- European Banking Authority (2017). *Guidelines on PD Estimation, LGD Estimation and the Treatment of Defaulted Exposures*. EBA/GL/2017/16.
- Figueroa, R. L., Zeng-Treitler, Q., Kandula, S., and Ngo, L. H. (2012). Predicting sample size required for classification performance. *BMC Medical Informatics and Decision Making*, 12, 8.
- Frénay, B., and Verleysen, M. (2014). Classification in the presence of label noise: A survey. *IEEE Transactions on Neural Networks and Learning Systems*, 25(5), 845-869.
- Friedman, J. H., and Popescu, B. E. (2008). Predictive learning via rule ensembles. *The Annals of Applied Statistics*, 2(3), 916-954.
- Frye, J. (2000). Depressing recoveries. *Risk*, 13(11), 108-111.
- Frye, J., and Jacobs, M. (2012). Credit loss and systematic loss given default. *Journal of Credit Risk*, 8(1).
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44.
- Geifman, Y., and El-Yaniv, R. (2017). Selective classification for deep neural networks. *Advances in Neural Information Processing Systems*, 30.
- Gordy, M. B. (2003). A risk-factor model foundation for ratings-based bank capital rules. *Journal of Financial Intermediation*, 12(3), 199-232.
- Gorishniy, Y., Rubachev, I., and Babenko, A. (2022). On embeddings for numerical features in tabular deep learning. *NeurIPS*.
- Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS*.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, 1321-1330.
- Hand, D. J., and Henley, W. E. (1993). Can reject inference ever work? *IMA Journal of Mathematics Applied in Business and Industry*, 5(1), 45-55.
- Hanley, J. A., and McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29-36.
- Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS*.
- Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., and Rosati, R. A. (1982). Evaluating the yield of medical tests. *JAMA*, 247(18), 2543-2546.
- International Accounting Standards Board (2014). *IFRS 9 Financial Instruments*. IFRS Foundation.
- Kamiran, F., and Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems*, 33(1), 1-33.
- Jafry, Y., and Schuermann, T. (2004). Measurement, estimation and comparison of credit migration matrices. *Journal of Banking and Finance*, 28(11), 2603-2639.
- Kaplan, E. L., and Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457-481.
- Kaufman, S., Rosset, S., Perlich, C., and Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Kendall, M. G. (1938). A new measure of rank correlation. *Biometrika*, 30(1/2), 81-93.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Kull, M., Silva Filho, T., and Flach, P. (2017). Beta calibration: A well-founded and easily implemented improvement on logistic calibration for binary classifiers. *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR 54, 623-631.
- Kutner, M. H., Nachtsheim, C. J., Neter, J., and Li, W. (2005). *Applied Linear Statistical Models* (5th ed.). McGraw-Hill/Irwin.
- Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*.
- Lopez-Paz, D., and Oquab, M. (2017). Revisiting classifier two-sample tests. *International Conference on Learning Representations*.
- Loshchilov, I., and Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Liu, J., Shen, D., Zhang, Y., Dolan, B., Carin, L., and Chen, W. (2022). What makes good in-context examples for GPT-3? *Proceedings of Deep Learning Inside Out (DeeLIO 2022): The 3rd Workshop on Knowledge Extraction and Integration for Deep Learning Architectures*, 100-114.
- Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., and Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*, 12, 157-173.
- Lucas, J. M., and Saccucci, M. S. (1990). Exponentially weighted moving average control schemes: properties and enhancements. *Technometrics*, 32(1), 1-12.
- Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Manakul, P., Liusie, A., and Gales, M. J. F. (2023). SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 9004-9017.
- Marx, C. T., Calmon, F. P., and Ustun, B. (2020). Predictive multiplicity in classification. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.
- Meinshausen, N., and Bühlmann, P. (2010). Stability selection. *Journal of the Royal Statistical Society: Series B*, 72(4), 417-473.
- Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W., Koh, P. W., Iyyer, M., Zettlemoyer, L., and Hajishirzi, H. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. *EMNLP*.
- Montgomery, D. C. (2009). *Introduction to Statistical Quality Control* (6th ed.). Wiley.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239-281.
- Natarajan, N., Dhillon, I. S., Ravikumar, P., and Tewari, A. (2013). Learning with noisy labels. *Advances in Neural Information Processing Systems*, 26.
- Niculescu-Mizil, A., and Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML*.
- Nogueira, S., Sechidis, K., and Brown, G. (2018). On the stability of feature selection algorithms. *Journal of Machine Learning Research*, 18(174), 1-54.
- Northcutt, C. G., Jiang, L., and Chuang, I. L. (2021). Confident learning: Estimating uncertainty in dataset labels. *Journal of Artificial Intelligence Research*, 70, 1373-1411.
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.
- Panickssery, A., Bowman, S. R., and Feng, S. (2024). LLM evaluators recognize and favor their own generations. *NeurIPS*.
- Papke, L. E., and Wooldridge, J. M. (1996). Econometric methods for fractional response variables with an application to 401(k) plan participation rates. *Journal of Applied Econometrics*, 11(6), 619-632.
- Peduzzi, P., Concato, J., Kemper, E., Holford, T. R., and Feinstein, A. R. (1996). A simulation study of the number of events per variable in logistic regression analysis. *Journal of Clinical Epidemiology*, 49(12), 1373-1379.
- Perlich, C., Provost, F., and Simonoff, J. S. (2003). Tree induction vs. logistic regression: A learning-curve analysis. *Journal of Machine Learning Research*, 4, 211-255.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61-74.
- Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP*.
- Roberts, S. W. (1959). Control chart tests based on geometric moving averages. *Technometrics*, 1(3), 239-250.
- Robertson, S., and Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333-389.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581-592.
- Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21-41.
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function. *Journal of Statistical Planning and Inference*, 90(2), 227-244.
- Shorrocks, A. F. (1978). The measurement of mobility. *Econometrica*, 46(5), 1013-1024.
- Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn and A. W. Tucker (Eds.), *Contributions to the Theory of Games II* (pp. 307-317). Princeton University Press.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
- Sun, X., and Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 1389-1393.
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437-450.
- Tian, K., Mitchell, E., Zhou, A., Sharma, A., Rafailov, R., Yao, H., Finn, C., and Manning, C. D. (2023). Just ask for calibration: Strategies for eliciting calibrated confidence scores from language models fine-tuned with human feedback. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*.
- Ustun, B., Spangher, A., and Liu, Y. (2019). Actionable recourse in linear classification. *FAT\**.
- van Buuren, S., and Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software*, 45(3), 1-67.
- Vasicek, O. A. (2002). The distribution of loan portfolio value. *Risk*, 15(12), 160-162.
- Verbraken, T., Bravo, C., Weber, R., and Baesens, B. (2014). Development and application of consumer credit scoring models using profit-based classification measures. *European Journal of Operational Research*, 238(2), 505-513.
- Vovk, V., and Petej, I. (2014). Venn-Abers predictors. *Proceedings of the 30th Conference on Uncertainty in Artificial Intelligence*.
- Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Wachter, S., Mittelstadt, B., and Russell, C. (2018). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law and Technology*, 31(2), 841-887.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. (2023). Self-consistency improves chain of thought reasoning in language models. *International Conference on Learning Representations*.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259.
- Wood, S. N. (2017). *Generalized Additive Models: An Introduction with R* (2nd ed.). Chapman and Hall/CRC.
- Xiong, M., Hu, Z., Lu, X., Li, Y., Fu, J., He, J., and Hooi, B. (2024). Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. *International Conference on Learning Representations*.
- Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694-699.
- Zadrozny, B., Langford, J., and Abe, N. (2003). Cost-sensitive learning by cost-proportionate example weighting. *Proceedings of the 3rd IEEE International Conference on Data Mining*, 435-442.
- Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS Datasets and Benchmarks Track*.

## License

MIT. See [LICENSE](LICENSE).
