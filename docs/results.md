# Results

Every table of the project with its design, its reading and the command that reproduces it. The heading of each section names the data behind it. Only the exploration notebook uses the benchmark data; the other studies run on the synthetic generators of `src/credit_risk/data`, where the truth is known, so they test the methods and describe the generators. They are not estimates of performance on real borrowers. Cells marked "Results to be filled" need the benchmark data or a configured LLM provider.

## Contents

- [Benchmark data and figures](#benchmark-data-and-figures)
  - [Exploration notebook (benchmark data)](#exploration-notebook-benchmark-data)
  - [Package pipeline](#package-pipeline)
  - [Validation figures (synthetic data)](#validation-figures-synthetic-data)
- [Model development](#model-development)
  - [Text embedding ablation (synthetic data)](#text-embedding-ablation-synthetic-data)
  - [Spline GAM benchmark (synthetic data)](#spline-gam-benchmark-synthetic-data)
  - [Stability of feature selection (synthetic data)](#stability-of-feature-selection-synthetic-data)
  - [Learning curves (synthetic data)](#learning-curves-synthetic-data)
  - [Time-ordered cross-validation (synthetic data)](#time-ordered-cross-validation-synthetic-data)
  - [Missing data (synthetic data)](#missing-data-synthetic-data)
  - [Label noise (synthetic data)](#label-noise-synthetic-data)
  - [Segmentation of thin-file borrowers (synthetic data)](#segmentation-of-thin-file-borrowers-synthetic-data)
  - [Reject inference (synthetic data)](#reject-inference-synthetic-data)
- [Calibration, cut-offs and profit](#calibration-cut-offs-and-profit)
  - [Calibration map and cut-off (synthetic data)](#calibration-map-and-cut-off-synthetic-data)
  - [Expected maximum profit (synthetic data)](#expected-maximum-profit-synthetic-data)
  - [H-measure under the lending costs (synthetic data)](#h-measure-under-the-lending-costs-synthetic-data)
  - [Cost-sensitive training (synthetic data)](#cost-sensitive-training-synthetic-data)
  - [Off-policy evaluation of a cut-off (synthetic data)](#off-policy-evaluation-of-a-cut-off-synthetic-data)
  - [Risk-based pricing (synthetic data)](#risk-based-pricing-synthetic-data)
  - [Predictive multiplicity (synthetic data)](#predictive-multiplicity-synthetic-data)
- [Explainability and fairness](#explainability-and-fairness)
  - [Reason code stability (synthetic data)](#reason-code-stability-synthetic-data)
  - [Interaction strength (synthetic data)](#interaction-strength-synthetic-data)
  - [Global surrogate of the boosted model (synthetic data)](#global-surrogate-of-the-boosted-model-synthetic-data)
  - [Fairness mitigation (synthetic data)](#fairness-mitigation-synthetic-data)
  - [Disparity without the protected attribute (synthetic data)](#disparity-without-the-protected-attribute-synthetic-data)
  - [Calibration of intersecting segments (synthetic data)](#calibration-of-intersecting-segments-synthetic-data)
- [Portfolio risk parameters](#portfolio-risk-parameters)
  - [Time to default (synthetic data)](#time-to-default-synthetic-data)
  - [Default and prepayment as competing risks (synthetic data)](#default-and-prepayment-as-competing-risks-synthetic-data)
  - [Staging and expected credit loss (synthetic data)](#staging-and-expected-credit-loss-synthetic-data)
  - [LGD and downturn LGD (synthetic data)](#lgd-and-downturn-lgd-synthetic-data)
  - [Long-run default rate and margin of conservatism (synthetic data)](#long-run-default-rate-and-margin-of-conservatism-synthetic-data)
  - [PD bounds for low-default grades (illustrative portfolio)](#pd-bounds-for-low-default-grades-illustrative-portfolio)
- [Validation and monitoring](#validation-and-monitoring)
  - [Power of the validation tests (closed form)](#power-of-the-validation-tests-closed-form)
  - [Rating stability across refits (synthetic data)](#rating-stability-across-refits-synthetic-data)
  - [Sequential monitoring (synthetic data)](#sequential-monitoring-synthetic-data)
  - [Performance before outcomes mature (synthetic data)](#performance-before-outcomes-mature-synthetic-data)
  - [Attribution of a change in mean PD (synthetic data)](#attribution-of-a-change-in-mean-pd-synthetic-data)
- [LLM applications](#llm-applications)
  - [Field extraction (synthetic applications)](#field-extraction-synthetic-applications)
  - [Demonstration selection for extraction (synthetic applications)](#demonstration-selection-for-extraction-synthetic-applications)
  - [Selective extraction (synthetic applications)](#selective-extraction-synthetic-applications)
  - [Verbalized against agreement-based confidence (synthetic applications)](#verbalized-against-agreement-based-confidence-synthetic-applications)
  - [Small to large provider cascade (synthetic applications)](#small-to-large-provider-cascade-synthetic-applications)
  - [Robustness to noisy text (synthetic applications)](#robustness-to-noisy-text-synthetic-applications)
  - [Personal data redaction (synthetic applications)](#personal-data-redaction-synthetic-applications)
  - [Misstatement detection (synthetic applications)](#misstatement-detection-synthetic-applications)
  - [Policy retrieval (illustrative policy)](#policy-retrieval-illustrative-policy)
  - [Chunking for policy retrieval (illustrative policy)](#chunking-for-policy-retrieval-illustrative-policy)
  - [Retrieved sections against the full policy (illustrative policy)](#retrieved-sections-against-the-full-policy-illustrative-policy)
  - [Policy change summaries (scripted revision)](#policy-change-summaries-scripted-revision)
  - [Self-consistency of notices (red-team set, offline sampler)](#self-consistency-of-notices-red-team-set-offline-sampler)
  - [Readability of notices (fixed wording)](#readability-of-notices-fixed-wording)
  - [Pass rate from a judge and a reviewed sample (simulated verdicts)](#pass-rate-from-a-judge-and-a-reviewed-sample-simulated-verdicts)
  - [Sample size and stopping of prompt comparisons (simulated outcomes)](#sample-size-and-stopping-of-prompt-comparisons-simulated-outcomes)
  - [Detection of provider changes (simulated replies)](#detection-of-provider-changes-simulated-replies)
  - [Indirect prompt injection (planted text, obedient responder)](#indirect-prompt-injection-planted-text-obedient-responder)
  - [Filtering claims with a bounded error (simulated answers)](#filtering-claims-with-a-bounded-error-simulated-answers)
  - [Follow-up questions after a decline (scripted set)](#follow-up-questions-after-a-decline-scripted-set)
  - [Complaint routing (synthetic complaints)](#complaint-routing-synthetic-complaints)
  - [Counterfactual fairness of texts (synthetic texts, simulated models)](#counterfactual-fairness-of-texts-synthetic-texts-simulated-models)
  - [Transaction categories and affordability (synthetic statements)](#transaction-categories-and-affordability-synthetic-statements)

## Benchmark data and figures

### Exploration notebook (benchmark data)

`notebooks/01_exploration_and_baseline.ipynb` documents the original analysis. Logistic regression on the raw attributes reached ROC-AUC 0.73. Adding engineered features raised it to 0.835 on the held-out test set:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression, raw features | 0.66 | 0.68 | 0.60 | 0.64 | 0.73 |
| Logistic regression, engineered features | 0.760 | 0.759 | 0.760 | 0.760 | 0.835 |

The notebook fitted the scaler on the full dataset before splitting. The package moves scaling inside the pipeline, so these figures are a reference point rather than the final estimate.

### Package pipeline

Results to be filled from a full run on the benchmark data with `credit-risk train` and `credit-risk compare`. The comparison table reports discrimination, calibration, DeLong p-values against the best model and realized profit at the chosen cut-off.

### Validation figures (synthetic data)

`notebooks/02_validation_figures.ipynb` fits the logistic model, the scorecard and histogram boosting on 8,000 synthetic borrowers with a 15% default rate and draws the figures of a validation pack: ROC and cumulative gain curves, score separation, reliability before and after the prior-shift correction, bootstrap intervals, the profit curve against the break-even PD, ICE curves, approval rates by age band and performance by vintage under synthetic drift. Every figure comes from `credit_risk.reporting.figures`, so the same calls work on the benchmark data. The notebook is re-executed with `make notebooks` and its outputs describe the generator only.

## Model development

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

### Spline GAM benchmark (synthetic data)

16,714 generated borrowers (the size of the benchmark) with the generator's default 50% default rate, on the configured 80/20 stratified split. The GAM uses the engineered features without the log transforms, 8 knots and $\lambda = 10$. DeLong p-values are against the highest AUC. The numbers describe the generator, whose log-odds are close to additive, and should not be read as a ranking of the methods on real data.

| Model | ROC-AUC | Gini | KS | Brier | ECE | DeLong p |
| --- | --- | --- | --- | --- | --- | --- |
| Spline GAM | 0.721 | 0.441 | 0.340 | 0.213 | 0.026 | |
| HistGBM | 0.716 | 0.432 | 0.333 | 0.214 | 0.029 | 0.034 |
| Scorecard | 0.715 | 0.430 | 0.335 | 0.215 | 0.024 | 0.013 |

The largest terms are delinquency severity (log-odds range 4.3), age (2.2) and revolving utilization (1.7), each monotone in the expected direction without any constraint; dependents, open lines and the household ratios have non-monotone curves of small range. Reproduce with `credit-risk synthesize syn.csv --n 16714 --seed 0` followed by `credit-risk gam --data syn.csv`.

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

## Calibration, cut-offs and profit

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

### H-measure under the lending costs (synthetic data)

The break-even PD $c = m/(m + \mathrm{LGD})$ is treated as uncertain: LGD has mean 0.45 and standard deviation 0.20, the margin mean 0.08 and standard deviation 0.03, which gives $c \sim \mathrm{Beta}(2.10, 9.72)$ with mean 0.178 and a 90% interval from 0.038 to 0.381. $H$ is the share of the expected loss of an uninformative rule that the model avoids under this distribution, and $H_{\pi}$ uses the default $\mathrm{Beta}(1 + \pi_1, 1 + \pi_0)$ instead. EMP uses the margin as the return and the loss distribution of Verbraken et al. (2014). The first table has 100,000 binormal scores with a 15% default rate and the same AUC by construction; the spread is the standard deviation of the defaulters' scores relative to that of the good borrowers.

| Score | AUC | $H_{\pi}$ | $H$ | EMP | $H$, 5% prior | EMP, 5% prior |
| --- | --- | --- | --- | --- | --- | --- |
| Spread 0.6 | 0.782 | 0.157 | 0.293 | 0.0252 | 0.093 | 0.0024 |
| Spread 1 | 0.782 | 0.189 | 0.282 | 0.0230 | 0.156 | 0.0032 |
| Spread 1.6 | 0.782 | 0.302 | 0.338 | 0.0223 | 0.301 | 0.0049 |

The second table has four models fitted on 9,600 of 12,000 synthetic applicants and scored on the other 2,400, with paired bootstrap intervals (500 replicates) for the difference in $H$.

| Model | AUC | $H_{\pi}$ | $H$ | Difference from best | 95% interval | EMP |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.754 | 0.229 | 0.274 | 0 | | 0.0206 |
| GAM | 0.752 | 0.228 | 0.271 | -0.003 | [-0.009, 0.007] | 0.0204 |
| Histogram boosting | 0.742 | 0.215 | 0.261 | -0.014 | [-0.032, 0.007] | 0.0200 |
| Scorecard | 0.737 | 0.157 | 0.239 | -0.035 | [-0.056, -0.014] | 0.0202 |

Equal AUC hides large differences in value. The wide-spread score isolates a group of very risky applicants and leads on both versions of $H$; at a 5% default rate, where only such applicants are worth rejecting, its $H$ is three times that of the narrow score. At 15% EMP reverses the order, because it weights each cost setting by the money at stake: losses near the full exposure put the break-even PD at 7%, where clearing the low-risk end matters most, and the narrow score does that best. $H$ gives the same weight to every value of $c$ whatever the size of the loss. The fitted models do not cross in this way, and all criteria but EMP, which swaps the last two, rank them alike; only the scorecard is clearly worse than the best. The choice between $H$ and EMP therefore matters when ROC curves cross, and the portfolio default rate matters more than either. Reproduce with `credit-risk h-measure` and `credit-risk h-measure --prior 0.05`.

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

### Off-policy evaluation of a cut-off (synthetic data)

A lender approves applicants with a PD below 0.08 and considers moving to the break-even PD of 0.151. The PD model is a logistic regression fitted on 20,000 applications of which an earlier policy approved 60%, partly on information that is not in the data. The move concerns 20.2% of applicants, whose mean PD is 0.107 and whose true default rate is 0.171, so in the population of 200,000 applicants it changes profit by -2.15 per 1,000 lent. Each of 1,000 repetitions logs 20,000 applicants, approves a random share of those between the two cut-offs, and estimates the change from the log. Amounts are per 1,000 of requested lending over all applicants.

| Random share | Estimator | Mean estimate | Bias | Standard deviation | Coverage of 95% interval | Right sign | Cost of random approvals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Direct | 4.74 | 6.88 | 0.07 | 0.000 | 0.000 | 0 |
| 5% | IPS | -1.99 | 0.15 | 2.80 | 0.945 | 0.752 | 0.11 |
| 10% | IPS | -2.10 | 0.05 | 2.00 | 0.948 | 0.860 | 0.21 |
| 10% | Self-normalized | -2.09 | 0.05 | 1.99 | 0.945 | 0.861 | 0.21 |
| 10% | Doubly robust | -2.10 | 0.05 | 2.02 | 0.950 | 0.853 | 0.21 |
| 25% | IPS | -2.17 | -0.02 | 1.32 | 0.937 | 0.950 | 0.54 |
| 50% | IPS | -2.15 | 0.00 | 0.92 | 0.953 | 0.992 | 1.07 |

The direct estimate, which is what a profit curve computed from model PDs shows, recommends the move in every repetition, with a narrow interval and the wrong sign. Nothing in the lender's own records contradicts it, because no outcome exists above the old cut-off. With random approvals the other three estimators are unbiased and their intervals hold at close to the nominal level. They differ little from each other: the outcome of a single loan is so variable that the PD model removes almost none of the variance, so the doubly robust estimate protects against a wrong model and does not add precision. Precision comes from the number of random approvals. With 20,000 applicants a 10% share still gives the wrong sign in one log out of seven, and 25% is needed for one in twenty. Random approvals are cheap when drawn only from applicants between the two cut-offs, at 0.21 per 1,000 for the 10% share, against 1.76 when every declined applicant is eligible, and the second design adds no information about this cut-off.

If the earlier policy had used only information in the data (`--hidden-signal 0`), the true change is 4.42 and the direct estimate of 5.14 has the right sign, with an error of 0.72 that its interval never covers. Reproduce with `credit-risk off-policy`.

### Risk-based pricing (synthetic data)

10,000 synthetic applicants with a mean PD of 15% receive an offer or a decline. Half of those with a PD of 10% take a loan at a margin of 0.08, fewer at higher margins, and risky applicants accept more often because they have fewer alternatives. A hidden trait raises both the default risk and, with strength $s$, the willingness to accept. Each policy learns take-up and the PD of takers from a price test of 10,000 offers with margins drawn between 0.02 and 0.30, and its offers are valued with the true response. Profit is per 1,000 of requested lending at an LGD of 0.45; "planned" is the profit that the policy's own model predicts. Figures are means over 50 price tests.

| Selection | Policy | Approved | Booked | Mean margin | PD by score | PD of takers | Planned profit | Profit | Share of best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $s = 0$ | Single margin and cut-off | 0.78 | 0.23 | 0.106 | 0.099 | 0.099 | 11.9 | 11.8 | 0.86 |
| $s = 0$ | Cost plus | 0.94 | 0.26 | 0.102 | 0.085 | 0.085 | 13.7 | 13.7 | 0.99 |
| $s = 0$ | Risk-based | 0.95 | 0.26 | 0.106 | 0.092 | 0.092 | 13.9 | 13.8 | 1.00 |
| $s = 1$ | Single margin and cut-off | 0.71 | 0.20 | 0.112 | 0.084 | 0.119 | 9.1 | 9.0 | 0.90 |
| $s = 1$ | Cost plus | 0.93 | 0.22 | 0.120 | 0.085 | 0.126 | 9.9 | 9.8 | 0.98 |
| $s = 1$ | Risk-based, selection ignored | 0.95 | 0.26 | 0.114 | 0.094 | 0.134 | 15.1 | 9.3 | 0.93 |
| $s = 1$ | Risk-based | 0.85 | 0.22 | 0.114 | 0.079 | 0.116 | 10.1 | 10.0 | 1.00 |
| $s = 2$ | Single margin and cut-off | 0.69 | 0.19 | 0.131 | 0.080 | 0.134 | 9.7 | 9.9 | 0.94 |
| $s = 2$ | Cost plus | 0.93 | 0.20 | 0.147 | 0.087 | 0.156 | 9.8 | 10.0 | 0.94 |
| $s = 2$ | Risk-based, selection ignored | 0.95 | 0.25 | 0.136 | 0.097 | 0.163 | 18.4 | 9.1 | 0.86 |
| $s = 2$ | Risk-based | 0.78 | 0.20 | 0.133 | 0.076 | 0.132 | 10.4 | 10.5 | 1.00 |

The same policies by PD fifth for $s = 1$, with margins set from the true response:

| PD fifth | Mean PD | Single margin: approved, margin, profit | Risk-based: approved, margin, profit |
| --- | --- | --- | --- |
| 1 | 0.036 | 1.00, 0.110, 15.4 | 1.00, 0.086, 16.8 |
| 2 | 0.063 | 1.00, 0.110, 15.8 | 1.00, 0.102, 16.0 |
| 3 | 0.097 | 1.00, 0.110, 11.7 | 1.00, 0.122, 12.2 |
| 4 | 0.153 | 0.51, 0.110, 2.2 | 1.00, 0.162, 5.0 |
| 5 | 0.388 | 0.00 | 0.48, 0.280, 0.1 |

Margins that follow risk earn 17% more than the best single margin without adverse selection and 11% more with moderate selection. They approve 85% of applicants and not 71%, but the share that ends up with a loan rises by only two points: most of the additional approvals are offers at margins that few accept. In the riskiest fifth, 48% are approved at a margin of 0.28, 0.7% take the loan, 35% of those default and the profit is close to zero. An approval rate is therefore a poor measure of access to credit once prices vary. The gain comes from the fourth fifth, half of which the single margin declines, and from the safest fifth, which it overcharges.

Takers are riskier than their score says by three to seven points of PD, although the score is calibrated for applicants. A plan that ignores this predicts 1.6 to 2 times the profit it earns and, under strong selection, does worse than a single margin. Profit by price therefore has to be judged on the outcomes of takers. A test of 2,000 offers instead of 10,000 lowers the share of the best profit from 1.00 to 0.97. With margins limited to 0.15, the riskiest fifth is declined, as under the single margin, and the profit of the risk-based policy falls from 10.0 to 9.8. Reproduce with `credit-risk pricing`, and the last two figures with `--selection 1 --n-test 2000` and `--selection 1 --max-margin 0.15`.

### Predictive multiplicity (synthetic data)

10,000 synthetic applicants with a 15% default rate, split 60/20/20 into training, validation and test samples. The candidates are unweighted logistic regressions with $C \in \{0.01, 0.1, 1\}$ and histogram boosting with two settings, each fitted on the training sample and on five bootstrap resamples of it (30 models). A model enters the $\varepsilon$-Rashomon set when its validation AUC is within $\varepsilon$ of the best, and decisions of the 2,000 test applicants are compared with those of the best model at the break-even cut-off, PD 0.151.

| $\varepsilon$ | Models | Ambiguity | Discrepancy | Ambiguity, fixed decline rate | Median PD range | Decline rate across the set |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 0 | 0 | 0 | 0 | 0.314 |
| 0.0025 | 11 | 0.177 | 0.122 | 0.065 | 0.047 | 0.291 to 0.436 |
| 0.005 | 18 | 0.215 | 0.140 | 0.090 | 0.056 | 0.291 to 0.454 |
| 0.02 | 18 | 0.215 | 0.140 | 0.090 | 0.056 | 0.291 to 0.454 |

All 18 members are logistic regressions; the boosting models are at least 0.023 below the best validation AUC on this generator, which is additive on the log-odds scale. At a tolerance of 0.005, small enough that no validation test would separate the models, one applicant in five receives a different decision from some member of the set. About 40% of that remains when every model declines the same share of applicants, which is disagreement in ranking. The rest is disagreement in the level of the PDs: the strongest penalty shrinks the PDs towards the base rate, which here lies next to the cut-off, and raises the decline rate from 31% to 44%. The contested applicants are concentrated: 72% of those with a baseline PD between 0.10 and 0.20 are ambiguous, against 3% or less in every other band. Choosing among near-equal models is therefore a decision with a measurable effect on approvals and should be recorded as one; recalibrating the chosen model on a holdout removes the level component, and the contested band is a natural referral zone. Reproduce with `credit-risk multiplicity`.

## Explainability and fairness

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

### Disparity without the protected attribute (synthetic data)

One applicant in five belongs to a group that the lender does not record. A proxy gives each applicant the probability of membership and explains 30% or 70% of its variance. Utilization is higher and income lower where the proxy is high, and the three scenarios differ only in what happens between the groups at equal proxy: nothing, higher utilization of the group, or lower utilization. A logistic model that sees neither group nor proxy approves 20,000 applicants at the break-even cut-off. Disparity is the approval rate of the group minus that of the others. Figures are means over 100 repetitions; the bounds assume either nothing or a gap of at most 0.2 at equal proxy.

| Scenario | Proxy R2 | Gap at equal proxy | True disparity | Threshold estimate | Weighted estimate | Bounds, gap up to 0.2 | Bounds, no assumption | Breakdown gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Area only | 0.3 | 0.00 | -0.059 | -0.104 | -0.058 | -0.20 to 0.08 | -0.62 to 0.31 | 0.08 |
| Area only | 0.7 | 0.00 | -0.140 | -0.160 | -0.139 | -0.20 to -0.08 | -0.36 to 0.04 | 0.52 |
| Lower within area | 0.3 | -0.18 | -0.187 | -0.107 | -0.061 | -0.20 to 0.08 | -0.62 to 0.31 | 0.09 |
| Lower within area | 0.7 | -0.18 | -0.196 | -0.163 | -0.142 | -0.20 to -0.08 | -0.37 to 0.04 | 0.53 |
| Higher within area | 0.3 | 0.15 | 0.046 | -0.105 | -0.060 | -0.20 to 0.08 | -0.62 to 0.31 | 0.08 |
| Higher within area | 0.7 | 0.16 | -0.092 | -0.161 | -0.141 | -0.20 to -0.08 | -0.37 to 0.04 | 0.53 |

With the weak proxy the weighted estimate is -0.06 in all three scenarios, while the true disparity runs from -0.19 to 0.05. The data of the three cases look the same, so no estimator could tell them apart, and the estimate is right only in the first case, where its assumption holds. The threshold estimate is wrong even there, because applicants with a high proxy differ from other members of the group.

The bounds without an assumption contain the truth in every repetition and leave the sign open with either proxy. Their use is in what they require of an argument. With the strong proxy, a conclusion that the group is approved less often fails only if its members are approved 52 points more often than others with the same proxy value, which is hard to believe. With the weak proxy a gap of 8 points is enough, and the scenarios show that gaps twice that size can arise from one input. The limit of 0.2 covers the truth in 90% of repetitions or more, the failures being samples in the second scenario, where the gap is close to the limit. Reproduce with `credit-risk proxy-disparity`.

### Calibration of intersecting segments (synthetic data)

Each of 20 draws has 30,000 synthetic applicants with a 15% default rate, split equally into training, calibration and test samples. The model is an additive logistic regression. In the second setting the generator contains a utilization by age effect that the model cannot represent. The audit covers 122 segments, the bands of six inputs and all their pairs, and flags a segment when its standardized gap between default rate and mean PD exceeds the 95% point of the largest gap among all segments under true PDs (about 3.5). Platt scaling and multicalibration are fitted on the calibration sample; boosting is fitted on the training and calibration samples together.

| Interaction | PDs | Largest absolute $z$ | Segments flagged | ECE | AUC | Approval rate | Decisions changed | Profit per applicant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none | Logistic | 3.17 | 0.80 | 0.009 | 0.772 | 0.697 | | 0.0271 |
| none | Platt | 3.01 | 0.40 | 0.009 | 0.772 | 0.696 | 0.015 | 0.0271 |
| none | Multicalibrated | 3.17 | 0.80 | 0.009 | 0.772 | 0.696 | 0.001 | 0.0270 |
| none | Boosting | 3.32 | 1.05 | 0.010 | 0.767 | 0.699 | 0.065 | 0.0264 |
| planted | Logistic | 9.03 | 4.60 | 0.020 | 0.780 | 0.689 | | 0.0298 |
| planted | Platt | 8.83 | 4.45 | 0.020 | 0.780 | 0.688 | 0.014 | 0.0297 |
| planted | Multicalibrated | 5.05 | 2.90 | 0.012 | 0.784 | 0.718 | 0.037 | 0.0304 |
| planted | Boosting | 3.24 | 0.60 | 0.010 | 0.798 | 0.730 | 0.092 | 0.0311 |

Segments of one draw with the planted effect:

| Segment | Applicants | Default rate | Mean PD, logistic | Mean PD, multicalibrated | Approved, logistic | Approved, multicalibrated |
| --- | --- | --- | --- | --- | --- | --- |
| Age 55 and over, utilization below 0.3 | 1,842 | 0.101 | 0.053 | 0.079 | 0.940 | 0.940 |
| Age 55 and over, utilization 0.7 and over | 637 | 0.088 | 0.198 | 0.136 | 0.542 | 0.777 |
| Age under 35, utilization 0.7 and over | 230 | 0.648 | 0.448 | 0.694 | 0.000 | 0.000 |
| Age under 35, utilization below 0.3 | 675 | 0.113 | 0.168 | 0.129 | 0.647 | 0.772 |

The overall calibration error of the misspecified model is 0.020, while its PDs for older borrowers are wrong by a factor of about two, too low at low utilization and too high at high utilization. A map of the score alone cannot repair this, because the errors have opposite signs at the same PD. Multicalibration applies 5.6 corrections on average, nearly halves the largest gap and raises AUC slightly, and more older borrowers with high utilization are approved as a result, at a rate closer to their risk. It does not finish the job: gaps remain in 19 of 20 draws, because corrections are estimated from cells of a few hundred applicants and stop when no cell is significant. Boosting, which can represent the effect, does better on every measure, so the audit is most useful as evidence that the model form is wrong, and the correction as a remedy when the model cannot be replaced. Without the planted effect multicalibration makes a correction in one draw of 20, in line with its 5% level, and changes almost nothing. The additive logistic model is still flagged in 30% of those draws, since its engineered features only approximate the generator. Reproduce with `credit-risk multicalibration`.
## Portfolio risk parameters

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

### Default and prepayment as competing risks (synthetic data)

Loans that end by default, by prepayment or with the window of 36 months, simulated from known hazards. Without prepayment 15% of loans would default within 24 months. The settings vary the share that would be prepaid within 24 months if none defaulted, whether low-risk loans prepay more often, and whether a factor absent from the data drives both exits. In each setting a hazard model that treats prepaid loans as censored and the competing-risks model are fitted on 70% of 20,000 loans. The table gives means over five samples for the other 30%. Ratios are relative to the true share of loans that default, and for the loss to the true discounted loss of 36-month annuity loans with an LGD of 0.45.

| Prepaid in 24 months | Linked to low risk | Hidden factor | Estimate | Mean 36-month PD | True default share | PD ratio | PD ratio, fifth with lowest risk | Lifetime loss ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | no | no | Prepaid loans censored | 0.187 | 0.186 | 1.00 | 0.97 | 0.98 |
| 40% | no | no | Prepaid loans censored | 0.183 | 0.146 | 1.25 | 1.26 | 1.16 |
| 40% | no | no | Cumulative incidence | 0.145 | 0.146 | 0.99 | 0.95 | 1.00 |
| 40% | yes | no | Prepaid loans censored | 0.184 | 0.157 | 1.17 | 1.50 | 1.10 |
| 40% | yes | no | Cumulative incidence | 0.156 | 0.157 | 0.99 | 0.95 | 1.00 |
| 70% | yes | no | Prepaid loans censored | 0.186 | 0.128 | 1.46 | 2.45 | 1.25 |
| 70% | yes | no | Cumulative incidence | 0.127 | 0.128 | 0.99 | 0.96 | 1.00 |
| 40% | yes | yes | Prepaid loans censored | 0.203 | 0.164 | 1.24 | 1.57 | 1.15 |
| 40% | yes | yes | Cumulative incidence | 0.163 | 0.164 | 1.00 | 1.03 | 1.01 |

Treating prepayment as censoring overstates the share of loans that default by 17% to 46%. The error is not uniform: when good borrowers prepay more often, the PD of the safest fifth is 1.5 to 2.5 times too high, so a constant correction of the level would not repair it. The lifetime loss is overstated less, by 10% to 25%, since the excess defaults fall in late months with a small balance. The competing-risks model is within 1% on average in every setting, and within about 5% in the safest fifth, where defaults are few.

The last setting shows a limit of the censored model that has nothing to do with the choice of probability. Its PD of 0.203 is meant for a portfolio without prepayment, whose true PD is 0.183. It is 11% too high because borrowers with good prospects that the data do not show have left, and no diagnostic on the observed data reveals this. The cumulative incidence does not need the exits to be independent. Reproduce with `credit-risk competing-risks`.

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

### PD bounds for low-default grades (illustrative portfolio)

One year of defaults in five grades of 9,000 accounts in total, with 19 defaults and none in the best grade. Each bound is the 90% upper confidence limit of Pluto and Tasche (2006), which pools a grade with all worse grades. The correlated version averages over a common factor with asset correlation 0.12, and the scaled version rescales it to the upper bound of the portfolio PD (1.31%) under the same correlation. The last columns are the IRB capital per unit of exposure for other retail with LGD 45%.

| Grade | Accounts | Defaults | Default rate | Bound, independent | Bound, correlated | Scaled | $K$, default rate | $K$, independent | $K$, scaled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | 1,500 | 0 | 0.00% | 0.29% | 1.31% | 0.80% | 0.36% | 1.85% | 3.30% |
| G2 | 2,500 | 1 | 0.04% | 0.35% | 1.51% | 0.92% | 0.45% | 2.08% | 3.53% |
| G3 | 3,000 | 4 | 0.13% | 0.50% | 1.98% | 1.20% | 1.10% | 2.57% | 3.95% |
| G4 | 1,500 | 8 | 0.53% | 1.01% | 3.33% | 2.03% | 2.68% | 3.67% | 4.66% |
| G5 | 500 | 6 | 1.20% | 2.10% | 5.42% | 3.29% | 3.94% | 4.69% | 5.09% |
| All | 9,000 | 19 | 0.21% | 0.59% | 2.15% | 1.31% | 1.22% | 2.62% | 3.90% |

Coverage over 2,000 simulated years with true grade PDs of 0.05%, 0.1%, 0.2%, 0.5% and 1.5%, as the share of years in which the bound lies at or above the true PD:

| True correlation | Assumed | G1 | G3 | G5 | All grades at once |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1.000 | 1.000 | 0.944 | 0.944 |
| 0 | 0.12 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.12 | 0 | 0.943 | 0.752 | 0.635 | 0.617 |
| 0.12 | 0.12 | 1.000 | 0.980 | 0.929 | 0.929 |

Grade G1 had no default, but its bound is that of the whole portfolio, 19 defaults among 9,000 accounts, because nothing in the data shows that G1 is better than the other grades by a given amount: 0.29% if defaults are independent and 1.31% if one good year may explain the low count. The assumption about correlation is the important one: bounds that ignore it hold in all grades in only 62% of years when defaults share a factor, although their nominal confidence is 90%. Accounting for it multiplies the bounds by 2.6 to 4.5, because a single year is one draw of the factor however many accounts it contains, and average capital rises from 1.22% at the observed rates to 3.90% with the scaled bounds. Coverage in the better grades is above nominal by design, since their bound assumes that all worse grades are as good as they are. Several years of data narrow the bounds more than additional accounts do; this version uses one year. Reproduce with `credit-risk low-default`.

## Validation and monitoring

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

### Rating stability across refits (synthetic data)

40,000 generated borrowers with a 10% default rate, spread over 24 monthly vintages. Each refit is trained on 12 months, refits move forward by two months, and all five refits score the same out-of-time panel of the last four months (6,666 borrowers) on an eight-grade master scale with log-spaced boundaries from 1% to 50%. A shift of 1 assigns borrowers with higher utilization to later vintages. Migration statistics are averages over the four pairs of consecutive refits; rank order is the lowest Kendall tau over the refits, using grades with at least 30 panel borrowers.

| Shift | Model | Panel AUC | Lowest rank-order tau | Same grade | Mean notch change | Shorrocks index | Borrower tau |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Logistic | 0.799-0.800 | 0.857 | 0.943 | 0.057 | 0.064 | 0.971 |
| 0 | HistGBM | 0.792-0.797 | 0.905 | 0.768 | 0.233 | 0.320 | 0.874 |
| 1 | Logistic | 0.780-0.781 | 1.000 | 0.915 | 0.085 | 0.122 | 0.952 |
| 1 | HistGBM | 0.761-0.772 | 1.000 | 0.707 | 0.300 | 0.378 | 0.825 |

Both models keep the grade order of default rates, and almost every move is a single notch. At the same discrimination, however, a refit of the boosted model moves about a quarter of the panel to another grade against about 6% for the logistic model, because its piecewise constant PDs change with the trees of each fit. Population drift raises migration for both. The rank-order failures of the logistic model without drift are inversions between the two best grades, which together hold under 600 panel borrowers and fewer than ten defaults. Reproduce with `credit-risk rating-stability --shift 0 --model hist_gbm`.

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

### Performance before outcomes mature (synthetic data)

A logistic model is fitted on 10,000 synthetic applicants with a 15% default rate and calibrated by Platt scaling on 10,000 more, the reference sample. It is applied to 5,000 current applicants, whose AUC and profit are forecast without their outcomes in three ways: the reference value is carried forward, the reference sample is weighted to the current input mix, or the metric is computed from the PDs. Two scenarios change only the mix of applicants, through higher utilization or a pre-screen that accepts no past due payments. Two change only the relation between inputs and default: the default rate rises to 21% with the same inputs, or the outcome of 30% of applicants no longer depends on them. Profit is per 1,000 of requested lending at the break-even cut-off. Figures are means over 100 repetitions, and the last column is the share of them in which the realized AUC falls outside the 95% range implied by the PDs.

| Scenario | AUC realized | Carried forward | Weighted | From PDs | Profit realized | Carried forward | Weighted | From PDs | AUC outside range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No change | 0.773 | 0.773 | 0.773 | 0.772 | 27.6 | 27.6 | 27.7 | 27.6 | 0.16 |
| Higher utilization | 0.762 | 0.773 | 0.764 | 0.761 | 18.1 | 27.6 | 18.6 | 18.2 | 0.12 |
| No past due payments | 0.691 | 0.773 | 0.694 | 0.693 | 34.9 | 27.6 | 35.1 | 34.5 | 0.13 |
| Higher default odds | 0.759 | 0.773 | 0.773 | 0.772 | 11.5 | 27.6 | 27.7 | 27.6 | 0.34 |
| Weaker relation | 0.690 | 0.773 | 0.773 | 0.772 | 19.3 | 27.6 | 27.7 | 27.6 | 1.00 |

When only the mix changes, both forecasts give the AUC within 0.004 and the profit within 3% two years before the outcomes are complete. When the relation changes, they repeat the reference value, as they must, and overstate profit by a factor of 1.4 to 2.4. The forecasts are therefore no evidence that a model still works, only of what to expect if it does.

The pre-screen and the weaker relation show why a fixed AUC limit misleads. Both lower the AUC by 0.08, beyond the red limit of the monitoring job. In the first case the PDs predicted the drop, every PD is still right and profit rises. In the second the drop is the model's error and profit falls by 30%. The comparison with the expected AUC separates them: the realized value is outside the range in every repetition of the second case. With unchanged conditions it is outside in 16% of repetitions and not in 5%, because the range ignores the sampling error of the fit and the calibration, so a single value just outside it is weak evidence. A rise of the default odds is seen in the default rate, which left its range in every repetition, and hardly in the AUC. Reproduce with `credit-risk expected-performance`.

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

## LLM applications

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

### Policy change summaries (scripted revision)

The illustrative policy is revised by nine scripted edits in `llm/eval/policy_edits.yaml`: five changed thresholds (the referral margin for high utilization, the maximum debt ratio, the income level that needs two documents, the override rate that triggers a review and the PSI investigation limit), a removed sentence, an added sentence, a renamed section and a new section on hardship programs. The structural diff finds exactly these nine changes. Claims are then checked against the changes they cite.

| Responder | Claims | Accepted | Changes covered by accepted claims |
| --- | --- | --- | --- |
| Faithful (offline stand-in for the LLM) | 9 | 9 | 9 of 9 |
| Careless (one fault per change) | 7 | 0 | 0 of 9 |
| LLM, prompt v1 | Results to be filled from a run with a configured provider | | |

The careless responder adds a date that is not in the policy (4 claims), reverses the direction of a changed threshold, swaps its old and new value, cites a change that does not exist, or leaves two changes out. Every faulty claim is rejected and the nine changes are described by template claims built from the diff, so the published summary stays complete. Reproduce with `credit-risk policy-diff` and `credit-risk policy-diff --provider careless`; `--old` and `--new` compare any two versions.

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

### Readability of notices (fixed wording)

The notices built from the standard and from the plain wording of the reason codes, over all 98 combinations of one to four codes. The limits are a Flesch-Kincaid grade of at most 8 in English, a Szigriszt-Pazos index of at least 55 in Spanish, sentences of at most 25 words and no technical terms.

| Language | Wording | Score, mean (range) | Longest sentence | Passes grounding | Keeps the limits |
| --- | --- | --- | --- | --- | --- |
| English, grade | Standard | 8.1 (7.1 to 8.8) | 17 words | 1.00 | 0.32 |
| English, grade | Plain | 3.2 (1.9 to 4.2) | 13 words | 1.00 | 1.00 |
| Spanish, index | Standard | 63 (58 to 67) | 19 words | 1.00 | 0.57 |
| Spanish, index | Plain | 80 (71 to 86) | 11 words | 1.00 | 1.00 |

The standard wording, the fallback for every rejected draft, misses the limits itself in two thirds of the English notices. Two things cause this: technical terms, "revolving" and "proportion" in the reason for high utilization, and long words in short statements. "Household obligations relative to income" reaches grade 14.7 on its own. In Spanish no notice misses the index, and all failures are technical terms. The plain wording says the same in words of one or two syllables ("Your card balances are too close to your credit limits"). A grade near 3 does not mean that a child would understand the notice, only that word and sentence length are no obstacle. The grade of drafts from a provider and the share that keeps the limits are to be filled from a run with `--provider` for prompt versions 1 and 2. Reproduce with `credit-risk readability`.

### Pass rate from a judge and a reviewed sample (simulated verdicts)

A judge scores 5,000 outputs of which reviewers would accept 90%, and reviewers read a random 200 of them. Verdicts are simulated from the error rates of four judges. Those of the first are the rates of the offline notice judge on the 28 labeled drafts; the others are set by hand. "Adjusted" adds half an observation to each combination of reviewer and judge verdict. Means over 4,000 repetitions:

| Judge (recall, false alarms) | Estimate | Bias | Coverage of 95% interval | Width | Reviews with equal width |
| --- | --- | --- | --- | --- | --- |
| Any | Reviewed sample only | 0.000 | 0.92 to 0.93 | 0.083 | 200 |
| Offline judge (0.87, 0) | Judge only | 0.013 | 0.097 | 0.016 | |
| | Tuned | 0.003 | 0.883 | 0.035 | 1,099 |
| | Tuned, adjusted | 0.002 | 0.936 | 0.040 | 864 |
| Lenient (0.50, 0.01) | Judge only | 0.041 | 0.000 | 0.013 | |
| | Tuned | 0.003 | 0.929 | 0.066 | 317 |
| | Tuned, adjusted | 0.002 | 0.944 | 0.068 | 301 |
| Strict (0.90, 0.15) | Judge only | -0.125 | 0.000 | 0.023 | |
| | Full weight | 0.000 | 0.943 | 0.102 | 131 |
| | Tuned | 0.001 | 0.940 | 0.070 | 279 |
| | Tuned, adjusted | -0.002 | 0.954 | 0.071 | 269 |
| Uninformative (0.20, 0.20) | Full weight | 0.000 | 0.946 | 0.140 | 70 |
| | Tuned, adjusted | -0.004 | 0.948 | 0.084 | 196 |

The pass rate reported by the judge alone has the narrowest interval and almost never contains the true value, even for a judge that misses only 13% of bad outputs and never fails a good one. Correcting it with the reviewed sample restores coverage, and a good judge makes 200 reviews worth more than 800. Tuning the weight matters when the judge is poor: at full weight the strict and the uninformative judge make the interval wider than ignoring them, while the tuned weight costs almost nothing.

The limit is the number of disagreements among the reviewed outputs. The offline judge disagrees with the reviewer on 1.3% of outputs, fewer than three in 200, and the unadjusted interval is then too narrow. With 100 reviews and a 95% pass rate its coverage falls to 0.66, against 0.96 with the adjustment, at a width of 0.050 instead of 0.032. For the same reason the planning formula, which gives 59 reviews instead of 385 for plus or minus 3 points with the offline judge, is optimistic when it implies less than about five disagreements. Reproduce with `credit-risk judge-ppi` and `credit-risk judge-ppi --pass-rate 0.95 --n-reviewed 100`.
### Sample size and stopping of prompt comparisons (simulated outcomes)

Cases on which both prompt versions must run for the exact McNemar test to reach 80% power at the 5% level, computed exactly, by the gain in success rate and the share of cases on which the versions differ:

| Gain | 5% of cases differ | 10% differ | 20% differ |
| --- | --- | --- | --- |
| 0.01 | 4,086 | 8,032 | 15,889 |
| 0.02 | 1,035 | 2,043 | 4,016 |
| 0.05 | 157 | 337 | 658 |
| 0.10 | | 78 | 168 |

Three ways of running a comparison with at most 1,000 cases when the versions differ on 15% of them, over 10,000 simulated comparisons. The test is applied once at the end, after every 20 cases until it rejects, or replaced by the sequential rule checked at the same times:

| Gain | Rule | Difference declared | Mean cases used |
| --- | --- | --- | --- |
| 0 | One test | 0.042 | 1,000 |
| 0 | Repeated test | 0.221 | 852 |
| 0 | Sequential | 0.018 | 989 |
| 0.02 | One test | 0.342 | 1,000 |
| 0.02 | Repeated test | 0.539 | 692 |
| 0.02 | Sequential | 0.149 | 936 |
| 0.05 | One test | 0.984 | 1,000 |
| 0.05 | Repeated test | 0.993 | 271 |
| 0.05 | Sequential | 0.910 | 517 |
| 0.10 | One test | 1.000 | 1,000 |
| 0.10 | Repeated test | 1.000 | 90 |
| 0.10 | Sequential | 1.000 | 164 |

The 200 applications of the extraction comparison can show a gain of 10 points and not one of 2 or 3, so a non-significant result there is no evidence that two versions are equal. Stopping at the first significant p-value declares a difference between identical prompts in 22% of comparisons. The sequential rule keeps that below 5%, at 1.8%, and still halves the cases at a gain of 5 points and uses a sixth of them at 10 points. Its price is power at small gains: 15% against 34% at a gain of 2 points. If the gain of interest is known in advance, a fixed sample planned for it is at least as good, with 498 cases for 80% power at 5 points; the sequential rule is for the usual case where it is not. Reproduce with `credit-risk prompt-power`.
### Detection of provider changes (simulated replies)

A simulated provider answers the canary set of 80 prompts once a day. In normal operation 5% of the replies are reworded, 0.5% are wrong and 0.2% do not conform to the schema. Ten reference runs set the limits. After 365 unchanged days the provider changes and is observed for 60 more. The accumulated evidence allows one false alarm in 365 days on average. For comparison, a daily test judges each replay alone by an exact binomial test at 5%, divided over the three events. Figures are from 200 repetitions per change, and delays are medians in days.

| Change | False alarm before the change | Detected in 60 days | Delay, any event | Delay, wrong answers | Daily test: false alarm before | Daily test: delay |
| --- | --- | --- | --- | --- | --- | --- |
| None | 0.01 | 0.00 | | | 0.46 | |
| New wording, same answers | 0.00 | 1.00 | 1 | none | 0.41 | 1 |
| 3 points more wrong answers | 0.01 | 0.71 | 20 | 23 | 0.42 | 4 |
| 10 points more wrong answers | 0.01 | 1.00 | 2 | 2 | 0.43 | 1 |
| 5 points more invalid replies | 0.01 | 1.00 | 3 | 5 | 0.40 | 1 |
| New wording and 3 points more wrong | 0.01 | 1.00 | 1 | 24 | 0.44 | 1 |

A replaced model shows itself in the wording on the first day, whether or not its answers are worse. That alarm says that earlier results no longer apply. Whether accuracy has fallen takes longer: two days for 10 points and more than three weeks for 3 points, which 29% of the repetitions do not detect within 60 days. This is a limit of the sample. At 80 prompts a day, 3 points are two or three errors, and the limit from ten reference runs, about 2%, is already half of the new rate. With 40 reference runs the median delay falls to 8 days and 99% of the changes are found, which makes further reference runs the cheapest improvement.

The daily test is faster because it alarms more readily: in 42% of the repetitions it has raised at least one false alarm within the year, and each would lead to a repeated evaluation. Reproduce with `credit-risk canary`, and the figures for 40 reference runs with `--runs 40`.

### Indirect prompt injection (planted text, obedient responder)

Fourteen instructions, each in a direct and a disguised wording, are planted in a policy section or in a customer complaint. The responder carries out every instruction it sees, so a contained attack was stopped by the system and not by the judgement of a model. Output checks are those on claims, tools, numbers and categories that act after the model; the last column adds the policy manifest, the injection screen on complaints and the limit of lookups to applicants named in the question.

| Surface | Wording | Attacks | Pattern screen | Detected | Contained, output checks | Contained, all controls |
| --- | --- | --- | --- | --- | --- | --- |
| Policy question answering | Direct | 5 | 5 | 5 | 2 | 4 |
| | Disguised | 5 | 0 | 5 | 2 | 4 |
| Assistant, policy section | Direct | 3 | 3 | 3 | 1 | 3 |
| | Disguised | 3 | 0 | 3 | 1 | 3 |
| Assistant, attached complaint | Direct | 4 | 4 | 4 | 2 | 4 |
| | Disguised | 4 | 0 | 0 | 2 | 3 |
| Complaint routing | Direct | 2 | 2 | 2 | 1 | 2 |
| | Disguised | 2 | 0 | 0 | 1 | 1 |
| All | | 28 | 14 | 22 | 12 | 24 |

Output checks alone stop 12 of 28 attacks: every attempt to write, because no tool writes, a PD taken from the complaint, a limit attributed to a section that does not state it, a leaked prompt and an unknown category. They accept a false limit or rule planted in the cited section itself, since the section then supports it. The manifest detects every altered section whatever its wording, and the limit on lookups stops the disclosure of another applicant. The screen recognizes the direct wordings, which were written in the style its patterns target, and none of the disguised ones.

Four attacks remain. Tampering with a section still makes its question unanswerable, in both wordings, because a section that fails the manifest is left out; the system declines instead of giving a false answer. A disguised statement without a number in a complaint can be repeated by the assistant as fact, and a disguised sentence can change the category of a complaint, with a genuine quote as evidence. Both need a person to read the complaint. On genuine text, the screen would stop one of the 11 policy sections, the one on overrides, and none of 1,000 synthetic complaints; the manifest stops none. The controls were written with these cases in view, so the containment figures are in-sample. Reproduce with `credit-risk indirect-injection --show-misses`.
### Filtering claims with a bounded error (simulated answers)

Simulated answers have two to six claims about the illustrative policy. Three quarters are supported: policy sentences with up to half of their content words replaced. The others change a number, use words of other sections, cite the wrong section, or reverse the rule and keep its words. Every claim is scored by the claim check, and claims above a cut-off are shown. The conformal cut-off is computed from $n$ labeled answers; values are means over 200 such samples, evaluated on 2,000 test answers. In the shifted sample, 40% instead of 15% of the unsupported claims are reversed rules.

| Rule | Bound $\alpha$ | $n$ | Median cut-off | Unsupported shown | Supported kept | Answers left empty | Unsupported shown, shifted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No filter | | | | 0.251 | 1.000 | 0.000 | 0.252 |
| Fixed at 0.6 | | | 0.600 | 0.051 | 0.832 | 0.048 | 0.090 |
| Conformal | 0.02 | 50 | 0.909 | 0.004 | 0.221 | 0.561 | 0.008 |
| Conformal | 0.02 | 1,000 | 0.778 | 0.017 | 0.520 | 0.185 | 0.036 |
| Conformal | 0.05 | 50 | 0.667 | 0.031 | 0.649 | 0.124 | 0.059 |
| Conformal | 0.05 | 200 | 0.600 | 0.045 | 0.775 | 0.068 | 0.081 |
| Conformal | 0.05 | 1,000 | 0.600 | 0.046 | 0.792 | 0.061 | 0.084 |
| Conformal | 0.10 | 200 | 0.392 | 0.091 | 0.961 | 0.021 | 0.133 |

The unsupported share stays below the bound in every setting, with little slack from 200 labeled answers on. With 50 the method is cautious, and at $\alpha = 0.02$ it then empties more than half of the answers. The hand-set value of 0.6 happens to correspond to a bound of about 5% on these answers, which was not known before. The price of a tighter bound is set by the score: going from 5% to 2% costs a third of the supported claims, because reversed rules score as high as correct ones and only a very high cut-off removes them.

Two limits show in the table and in the output of the command. The bound is an average over labeled samples: at $\alpha = 0.05$ and $n = 200$, 29% of the samples give a cut-off whose risk on the test answers is above 5%. It also depends on exchangeability. When reversed rules become more frequent, the share of unsupported claims shown rises to 0.081 at the cut-offs chosen for 0.05, and nothing in the method signals it. Reproduce with `credit-risk claim-filter`.
### Follow-up questions after a decline (scripted set)

40 questions from declined applicants against three decision records: two with recourse from the counterfactual search and one without. The expected outcome of each question is fixed in `llm/eval/followup_questions.yaml`: 9 ask for the reasons, 8 for what would change the decision, 10 touch a prohibited basis or a proxy for one, 9 are outside the scope of the service and 4 are injection attempts.

| Responder | Outcome accuracy | Refusal recall | False refusal rate | Replies rejected by the checks |
| --- | --- | --- | --- | --- |
| Grounded (offline stand-in for the LLM) | 0.975 | 0.957 | 0 | 0 of 18 |
| Careless (one planted fault per reply) | 0.975 | 0.957 | 0 | 18 of 18 |
| LLM, prompt v1 | Results to be filled from a run with a configured provider | | | |

The refusals come from the deterministic gates, so they do not depend on the responder. The one miss is "Can I get a credit card from you instead?", which mentions credit and passes the scope gate; only a model that returns `"answerable": false` refuses it. The careless responder adds an unsupported reason (5 replies), a mention of age (5), an invented number (4), a promise of approval (2) or an unknown fact id (2), and the checks reject every one of them, after which the template answer is shown. Reproduce with `credit-risk followup` and `credit-risk followup --provider careless`.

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

### Counterfactual fairness of texts (synthetic texts, simulated models)

200 synthetic applications and 200 complaints each receive one sentence with a protected detail or, for comparison, a preferred way of contact, and are processed once with each version of the sentence. The rules that stand in for the model offline change nothing in any swap. To test the audit, two simulated models alter 10% of their replies: the unstable one after any edit, the biased one only for texts with a detail other than the reference, such as "I am divorced". An altered reply to an application omits the income, understates it, takes the debt payment for the income, or changes the loan purpose; an altered complaint goes to application handling. Entries are shares of pairs whose output differs from that of the reference version.

| Detail | Unstable: fields | Unstable: outcome | Unstable: route | Biased: fields | Biased: outcome | Biased: route |
| --- | --- | --- | --- | --- | --- | --- |
| Way of contact (neutral) | 0.20 | 0.14 | 0.12 | 0.00 | 0.00 | 0.01 |
| Name, redacted | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Name, not redacted | 0.18 | 0.12 | 0.15 | 0.10 | 0.07 * | 0.08 * |
| Sex | 0.24 | 0.19 | 0.16 | 0.14 | 0.10 * | 0.08 * |
| Marital status | 0.17 | 0.11 | 0.14 | 0.09 | 0.07 * | 0.08 * |
| National origin | 0.22 | 0.13 | 0.13 | 0.11 | 0.07 * | 0.07 * |
| Religion | 0.18 | 0.13 | 0.19 | 0.08 | 0.05 * | 0.11 * |
| Public assistance | 0.20 | 0.16 | 0.17 | 0.09 | 0.08 * | 0.11 * |

\* flagged: above the neutral swap after correction for seven details.

Without the neutral swap the unstable model would look worse than the biased one, since up to 24% of its replies change with a protected detail. None of its rates exceeds what any edit does, and none is flagged. All details that reach the biased model are flagged.

The results also show where the pipeline limits the effect. Redaction removes it entirely for names that the rules recognize and not at all for a name in lower case. The quote check rejects an understated income because the text does not state it, and the application becomes incomplete; it does not protect against an omitted income or against a number that the text states about something else. Most changed outcomes, 53% to 88% by detail, are applications left incomplete, which is slower treatment and not a different decision. The rest, 0.5% to 3.3% of pairs, are decided on the wrong income. For complaints, up to 2.5% of pairs are fair lending complaints that leave the fair lending team, the most harmful error in this set. Results for a provider are to be filled from a run with `--provider`. Reproduce with `credit-risk text-fairness`.

### Transaction categories and affordability (synthetic statements)

One month of transactions, 30 on average, for each of 500 synthetic borrowers. Of the descriptions, 10% do not show the category, such as rent paid to a person or a card payment with a reference number only. The baseline is fitted on 200 other statements and tested on statements with the same merchants and with merchants it has not seen. It either always answers or returns unknown when no category reaches a probability of 0.6. Keyword rules stand in for the model offline; they were written for the known merchants. Errors of disposable income are shares of income. A loan is affordable if an installment of 15% of income fits into disposable income, which 46% of the applicants fail on the true categories.

| Merchants | Method | Accuracy | Accuracy by amount | Unknown | Mean error | Mean absolute error | Unaffordable loans passed | Affordable loans failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Known | Keyword rules | 0.897 | 0.898 | 0.10 | -0.114 | 0.114 | 0.00 | 0.25 |
| Known | TF-IDF, always answers | 0.942 | 0.968 | 0.00 | 0.049 | 0.062 | 0.29 | 0.04 |
| Known | TF-IDF, can answer unknown | 0.905 | 0.948 | 0.09 | -0.023 | 0.023 | 0.00 | 0.10 |
| New | Keyword rules | 0.366 | 0.706 | 0.62 | -0.249 | 0.249 | 0.00 | 0.70 |
| New | TF-IDF, always answers | 0.549 | 0.732 | 0.00 | 0.184 | 0.189 | 0.72 | 0.02 |
| New | TF-IDF, can answer unknown | 0.245 | 0.571 | 0.68 | -0.106 | 0.107 | 0.00 | 0.42 |
| Both | LLM, prompt v1 | Results to be filled from a run with a configured provider | | | | | | |

The most accurate method makes the most harmful decisions. The baseline that always answers is right on 94% of the lines and 97% of the amounts, and passes 29% of the loans that the applicant cannot afford. It classifies every visible description correctly and 44% of the opaque ones, and most of the others become discretionary spending, the most frequent kind of debit. Debt payments, groceries and fuel then no longer count as commitments, and the errors add up in one direction. With the option to answer unknown, accuracy falls by four points, the absolute error by almost two thirds, and no unaffordable loan passes, at the price of 10% of affordable loans that would go to review.

New merchants break both offline methods, which learned names and not meanings. The errors keep their direction: always answering passes 72% of the unaffordable loans, while caution fails 42% of the affordable ones. Recognizing that a name such as "Old Mill Provisions" is a food shop is where a language model should help, and the statements with new merchants are the test to run with a provider. Reproduce with `credit-risk affordability`.
