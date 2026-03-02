# Credit Risk Modeling: Two-Year Delinquency Prediction

[![CI](https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification/actions/workflows/ci.yml/badge.svg)](https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

This project estimates the probability that a borrower becomes 90 or more days past due within two years, and turns that estimate into a lending decision that can be explained, monitored and communicated. It started as an exploratory notebook on the Credit Risk Benchmark Dataset (16,714 borrowers, ten bureau attributes) and is now a tested Python package that covers the life of a credit model: scorecard and machine learning models, calibration and profit-based cut-offs, reason codes, fairness, validation, portfolio risk parameters, a scoring service and monitoring. A language model layer drafts adverse action notices and reads free-text applications. It never makes or changes a decision, and its output is checked against the source before it is used.

## Contents

- [Results](#results)
- [What the project covers](#what-the-project-covers)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [Method in brief](#method-in-brief)
- [LLM layer](#llm-layer)
- [Documentation](#documentation)
- [Testing and CI](#testing-and-ci)
- [Limitations](#limitations)
- [References](#references)

## Results

### Benchmark data

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic regression, raw features | 0.66 | 0.68 | 0.60 | 0.64 | 0.73 |
| Logistic regression, engineered features | 0.760 | 0.759 | 0.760 | 0.760 | 0.835 |

These figures come from the [exploration notebook](notebooks/01_exploration_and_baseline.ipynb), which fitted the scaler before splitting. The package scales inside the pipeline, so they are a reference point and not the final estimate. Results of the package pipeline are to be filled from a full run on the benchmark data with `credit-risk train` and `credit-risk compare`.

### Findings of the method studies

Each study runs on synthetic borrowers or texts whose true parameters are known, so it tests a method and not the benchmark population. Designs, full tables and the command behind every number are in [docs/results.md](docs/results.md).

| Question | Finding |
| --- | --- |
| Does calibration matter for the cut-off? | With balanced class weights and no calibration, the break-even rule approves 4.3% of applicants; after Platt scaling it approves 72.5% and profit per applicant rises from 0.003 to 0.027 of the loan ([study](docs/results.md#calibration-map-and-cut-off-synthetic-data)) |
| Is AUC enough to choose a model? | Three scores with the same AUC of 0.78 avoid between 28% and 34% of the expected loss at a 15% default rate and between 9% and 30% at 5%, because their ROC curves cross ([study](docs/results.md#h-measure-under-the-lending-costs-synthetic-data)) |
| Should costs enter at training or at the cut-off? | No class or example weighting earns more than an applicant-level cut-off on calibrated PDs, and the weighted scores can no longer be read as PDs ([study](docs/results.md#cost-sensitive-training-synthetic-data)) |
| Do equally good models agree on applicants? | Among models within 0.005 AUC of the best, one applicant in five gets a different decision from some model ([study](docs/results.md#predictive-multiplicity-synthetic-data)) |
| How should models be selected under drift? | Expanding-window folds pick the best candidate on future vintages in every draw; random folds give up 0.010 AUC ([study](docs/results.md#time-ordered-cross-validation-synthetic-data)) |
| Can reject inference repair selection bias? | Not when past approvals used information missing from the data: the PD of rejects is understated by half, and corrections work only through an assumption that cannot be tested ([study](docs/results.md#reject-inference-synthetic-data)) |
| Can past decisions show the profit of a looser cut-off? | Only with some random approvals: the estimate from model PDs alone recommends a loss-making cut-off in every simulated log, while inverse propensity weighting of random approvals removes the bias. Approving 25% of the applicants between the cut-offs, out of 20,000 in total, gives the right sign 95% of the time ([study](docs/results.md#off-policy-evaluation-of-a-cut-off-synthetic-data)) |
| What does risk-based pricing add? | 11% of profit over the best single margin under moderate adverse selection, and approvals of 85% instead of 71%, although only two points more of the applicants take a loan. Takers are riskier than their score says, and a plan that ignores this predicts 1.6 times the profit it earns ([study](docs/results.md#risk-based-pricing-synthetic-data)) |
| What does a year without defaults show? | Little on its own: pooled with the worse grades, the best grade of the example has a 90% upper PD bound of 0.3% if defaults are independent and 1.3% if they share a common factor. Bounds that ignore the factor hold in all grades in only 62% of simulated years ([study](docs/results.md#pd-bounds-for-low-default-grades-illustrative-portfolio)) |
| Can prepaid loans be treated as censored? | Not for provisions or pricing: the PD then describes a portfolio without prepayment and overstates the share of loans that default by 17% to 46%, and by a factor of up to 2.5 for the safest fifth when good borrowers repay early. Modeling both exits removes the bias ([study](docs/results.md#default-and-prepayment-as-competing-risks-synthetic-data)) |
| What does fairness cost? | Lifting every age band to a four-fifths floor costs about 5% of profit and equal approval rates about 16% ([study](docs/results.md#fairness-mitigation-synthetic-data)) |
| Can disparity be measured without the protected attribute? | Only within bounds: with a proxy that explains 30% of group membership, the usual estimate is -0.06 whether the true gap in approval rates is -0.19, -0.06 or 0.05. The bounds show what must be assumed for a conclusion: with a proxy that explains 70%, the sign is safe unless the groups differ by 52 points at equal proxy ([study](docs/results.md#disparity-without-the-protected-attribute-synthetic-data)) |
| Is a model with good overall calibration right for every segment? | Not if it misses an interaction: with an expected calibration error of 0.02, PDs of older borrowers are wrong by a factor of two in both low and high utilization. Segment corrections remove about half of the largest gap, and a model that can represent the effect removes it ([study](docs/results.md#calibration-of-intersecting-segments-synthetic-data)) |
| Are reason codes stable? | 5% noise in stated inputs leaves the first reason unchanged for 97.5% of applicants, but a refit on a resample changes the ordered list for about 70% ([study](docs/results.md#reason-code-stability-synthetic-data)) |
| How early is drift seen? | A CUSUM chart flags a one-point rise in the default rate after a median of nine batches of 200, while the PSI of a single batch does not move ([study](docs/results.md#sequential-monitoring-synthetic-data)) |
| Does a lower AUC mean a worse model? | Not by itself: a pre-screen and a partly broken relation to default both cost 0.08 of AUC, but only the second is an error of the model. Calibrated PDs predict the first drop to within 0.002 before any outcome is known, and cannot see the second ([study](docs/results.md#performance-before-outcomes-mature-synthetic-data)) |
| When can an extracted field be trusted? | Agreement between repeated extractions separates right from wrong values almost perfectly under simulated errors; confidence stated by the model is close in level but ranks errors poorly ([study](docs/results.md#verbalized-against-agreement-based-confidence-synthetic-applications)) |
| Can an LLM judge replace reviewers? | Not alone: the 95% interval of a judge that misses 13% of bad notices contains the true pass rate in 10% of simulated samples. Corrected by 200 random reviews it does in 94%, with the precision of about 860 reviews ([study](docs/results.md#pass-rate-from-a-judge-and-a-reviewed-sample-simulated-verdicts)) |
| When can a prompt comparison stop? | Not at the first p-value below 0.05: checked after every 20 cases, the test declares a difference between identical prompts in 22% of comparisons. A sequential test keeps this below 5% and halves the cases needed at a gain of five points ([study](docs/results.md#sample-size-and-stopping-of-prompt-comparisons-simulated-outcomes)) |
| Is an accurate classifier safe for an affordability check? | Not if it must always answer: at 94% accuracy on bank transactions, its errors move commitments into discretionary spending and pass 29% of the unaffordable loans. With the option to answer unknown, accuracy falls to 91% and none pass ([study](docs/results.md#transaction-categories-and-affordability-synthetic-statements)) |
| Does a name or marital status change how a text is processed? | It has to be measured against a neutral edit: a simulated unstable model changes 17% to 24% of its replies when such a detail is swapped, and 20% when only the preferred way of contact is. A simulated biased model is detected at 10% altered replies, and redaction removes the effect only for names it recognizes ([study](docs/results.md#counterfactual-fairness-of-texts-synthetic-texts-simulated-models)) |
| Would a silent model update be noticed? | Yes, by its wording on the first replay of 80 fixed prompts. A loss of accuracy of 10 points shows after 2 daily replays, and one of 3 points after a median of 20 when it is found within two months, which it is in 71% of cases. False alarms average at most one a year. Testing each replay alone raises a false alarm in 42% of years ([study](docs/results.md#detection-of-provider-changes-simulated-replies)) |
| What if an instruction is hidden in text the model reads? | Checks on the output stop 12 of 28 planted instructions when the model obeys all of them, since a sentence planted in a policy section supports its own citation. Fingerprints of approved sections and limits on lookups raise this to 24 ([study](docs/results.md#indirect-prompt-injection-planted-text-obedient-responder)) |

## What the project covers

| Area | Implementation |
| --- | --- |
| Data and features | Schema validation, synthetic generators with the benchmark schema, ratio and delinquency severity features, Weight of Evidence binning, text embeddings |
| Models | L1 logistic regression, points-based scorecard, spline GAM, histogram boosting, XGBoost and LightGBM with optional monotonic constraints, PyTorch MLP, stacking, discrete-time hazard model with default and prepayment as competing risks, two-stage LGD |
| Evaluation | AUC with DeLong tests, KS, Gini, Brier score, ECE, bootstrap intervals, nested cross-validation, out-of-time validation, expected maximum profit and H-measure under the lending costs, learning curves |
| Decisions | Platt, isotonic and beta calibration, prior-shift correction, profit-based cut-offs, their sensitivity and off-policy evaluation, risk-based pricing under adverse selection, conformal sets with a referral zone |
| Explainability and fairness | SHAP, Regulation B reason codes, counterfactual recourse, PDP and ICE, H-statistics, disparate impact and equal opportunity by age band with the cost of each remedy, bounds on disparity from a proxy when the attribute is not recorded, calibration audit of intersecting segments |
| Portfolio risk | Master scale with grade tests, IRB capital, Monte Carlo loss distribution, stress scenarios, PIT and TTC PDs, IFRS 9 style staging and ECL, margin of conservatism, PD bounds for low-default grades |
| Model risk | Leakage audit, adversarial validation, collinearity, multiplicity, rating stability, reproducibility check, validation checklist, model inventory record |
| Serving and monitoring | FastAPI service with a versioned contract, signed model bundles with data lineage, staged registry and rollback, shadow scoring, request logs without personal data, PSI, CUSUM and EWMA monitoring, expected performance before outcomes mature, ONNX export |
| LLM | Grounded adverse action notices in English and Spanish, field extraction, affordability from bank transactions, policy retrieval and question answering, complaint routing, analyst assistant, guardrails, counterfactual fairness audit, evaluation and cost budgets |

[docs/components.md](docs/components.md) describes each part with its module and command.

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

```
.
├── src/credit_risk/
│   ├── data/            schema, loader and synthetic generators
│   ├── features/        engineered features, WoE binning, text embeddings
│   ├── models/          pipelines, scorecard, GAM, MLP, stacking, survival, LGD, registry
│   ├── evaluation/      metrics, calibration, tests, profit and robustness studies
│   ├── explain/         SHAP, reason codes, counterfactuals, fairness
│   ├── portfolio/       rating scale, capital, stress testing, ECL, pricing
│   ├── validation/      leakage, sample shift, checklist, inventory, config schemas
│   ├── monitoring/      drift, monitoring job, control charts, attribution, tracking
│   ├── serving/         API, batch scoring, contracts, request logs and limits
│   ├── reporting/       figures and HTML validation report
│   └── llm/             client, prompts, policy corpus, checks and evaluation sets
├── app/                 Streamlit app for one applicant
├── configs/             model, monitoring, LLM budget and inventory settings
├── constraints/         tested dependency versions for Python 3.10 and 3.12
├── docs/                results, methods, operations
├── notebooks/           exploration on the benchmark, validation figures on synthetic data
├── scripts/             release, dependency, documentation, mutation and latency checks
└── tests/               unit, property and integration tests on synthetic data
```

## Getting started

```bash
git clone https://github.com/sahandyousefi/Predicting-2-Year-Loan-Classification.git
cd Predicting-2-Year-Loan-Classification
pip install -c constraints/python3.12.txt -e ".[dev,gbm,explain,report,serve]"
```

The constraints file installs the versions used in CI and can be left out. Further extras are `tune` (Optuna), `nn` (PyTorch), `onnx`, `app` (Streamlit), `track` (MLflow), `llm` and `embed`.

The dataset is not redistributed here; `data/README.md` gives the source. A synthetic sample with the same columns is enough to run everything:

```bash
credit-risk synthesize data/synthetic.csv
credit-risk train --data data/synthetic.csv                       # model bundle and holdout sample
credit-risk compare --data data/synthetic.csv --models logistic scorecard hist_gbm
credit-risk report --model artifacts/model.joblib --data artifacts/holdout.csv
credit-risk score artifacts/holdout.csv scored.csv --model artifacts/model.joblib
make serve                                                        # scoring API on port 8000
```

`docker compose up --build` trains on a synthetic sample and starts the API and the Streamlit app. Examples of every other command are in [docs/commands.md](docs/commands.md).

## Method in brief

The target is $y = 1$ if the borrower was 90 or more days past due within two years, and the models estimate $\mathrm{PD}(x) = \Pr(y = 1 \mid x)$. Models are fitted and compared on one stratified split, with hyperparameters tuned inside nested cross-validation and AUC differences judged by the DeLong test for correlated curves.

With margin $m$ per unit lent and loss given default $\mathrm{LGD}$, approval is profitable when

$$\mathrm{PD}(x) < \frac{m}{m + \mathrm{LGD}},$$

which requires calibrated probabilities. The benchmark default rate is far above that of a lending portfolio, so PDs can be moved to a target rate $\pi'$ by the shift $\operatorname{logit}\hat p' = \operatorname{logit}\hat p + \operatorname{logit}\pi' - \operatorname{logit}\pi$.

Each PD is decomposed into additive contributions on the log-odds scale, exactly for linear models and with TreeSHAP for tree ensembles. Contributions are summed to the borrower attribute they come from, and the largest positive ones become the reason codes of a decline. [docs/methodology.md](docs/methodology.md) gives the full design, derivations and assumptions.

## LLM layer

Language models are used where the input or the output is text, behind checks that do not depend on the model:

- Notices may cite only the reason codes of the decision, in order, without any prohibited basis or proxy for one. Limits on reading level, sentence length and technical terms can be added in English and Spanish. A draft that fails after a retry is replaced by fixed wording.
- An extracted field is accepted only with a verbatim quote from the application that contains its value, and model inputs always take the bureau value when one exists.
- Answers, commentary and summaries are verified claim by claim: numbers must appear in the cited source, and unsupported sentences are removed. For policy answers the cut-off can be set so that the expected share of unsupported claims that remain stays below a stated bound.
- Personal data is redacted before a prompt is built, applicant text is screened for prompt injection, policy sections must match their approved fingerprints, and the analyst assistant can only read records the question names.
- Prompts are versioned and locked by fingerprint. A new version is promoted on a paired test against the current one, and a fixed set of prompts is replayed to notice when a provider changes the model.

The client works with any OpenAI-compatible endpoint and with a deterministic mock, which all tests use. Figures that need a provider are marked "Results to be filled" until they are run. [docs/llm_design.md](docs/llm_design.md) covers the architecture, evaluation sets and failure modes, including the faults the checks are known to miss.

## Documentation

| Document | Content |
| --- | --- |
| [results.md](docs/results.md) | Every study with its design, tables, reading and command |
| [methodology.md](docs/methodology.md) | Notation, derivations, assumptions and references |
| [components.md](docs/components.md) | Each part of the package with its module and command |
| [commands.md](docs/commands.md) | Command examples by topic |
| [cli_reference.md](docs/cli_reference.md) | Every command with its arguments and defaults, generated from the parser |
| [llm_design.md](docs/llm_design.md) | Architecture, checks, evaluation and failure modes of the LLM layer |
| [model_card.md](docs/model_card.md) | Intended use, metrics and limitations of the model |
| [serving.md](docs/serving.md) | API contract, model bundles, registry, shadow scoring, logs and limits |
| [runbook.md](docs/runbook.md) | Deployment, rollback, key rotation and incident response |
| [development.md](docs/development.md) | Tests, mutation testing, latency budget, pinned dependencies and releases |
| [ROADMAP.md](ROADMAP.md) | Planned and completed work |

## Testing and CI

Tests run offline on synthetic data. They compare metrics with reference implementations, check invariants with property-based tests, run every command and every step of the runbook, check that the documentation refers only to commands, files and links that exist, and exercise the LLM checks with faulty replies. GitHub Actions runs linting, type checks and tests on Python 3.10 and 3.12 with pinned dependencies, and fails below 90% line coverage or when scoring exceeds its [latency budget](docs/development.md#latency-budget). Weekly jobs test the newest dependency releases, run the monitoring job on synthetic samples and run mutation tests of the metric, capital and reason code formulas, where every change of an operator or constant must fail a unit test or be listed as having no effect ([details](docs/development.md#mutation-testing)).

```bash
make lint typecheck test
```

## Limitations

- The benchmark has no application dates. Out-of-time validation is implemented and tested on synthetic vintages, but its results on the benchmark would only reflect the vintage generator, not real temporal stability.
- The default rate of the benchmark is far higher than in real portfolios. The prior-shift adjustment assumes that only the default rate differs; if the borrower mix also differs, PDs must be recalibrated on labeled data from the target portfolio.
- LGD, EAD and margin in the configuration are illustrative, and so is the simulated response of applicants to prices. Real take-up has to be measured in a price test.
- No protected attribute other than age is available, and the benchmark has no names or addresses from which to build a proxy. The bounds on disparity are therefore shown on synthetic applicants only.
- The credit policy used for retrieval is illustrative and was written for this project.
- Reject inference is studied on synthetic applicants only. The benchmark contains no rejected applicants, and on real data the choice of method and parceling factor cannot be validated without outcomes for some rejects.
- The loan-purpose text is synthetic. Any gain from text features measures the generator, not real applicants.
- The benchmark has no default or closure dates. The survival and competing-risks models are validated on simulated histories only, and the simulated prepayment does not react to interest rates.

## References

The main sources of the methods above; [methodology.md](docs/methodology.md#references), [llm_design.md](docs/llm_design.md#references) and [components.md](docs/components.md#references) list all works cited.

- Basel Committee on Banking Supervision (2006). *International Convergence of Capital Measurement and Capital Standards: A Revised Framework*. Bank for International Settlements.
- DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics*, 44(3), 837-845.
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973-978.
- Hand, D. J., and Henley, W. E. (1993). Can reject inference ever work? *IMA Journal of Mathematics Applied in Business and Industry*, 5(1), 45-55.
- Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS*.
- International Accounting Standards Board (2014). *IFRS 9 Financial Instruments*. IFRS Foundation.
- Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*.
- Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Marx, C. T., Calmon, F. P., and Ustun, B. (2020). Predictive multiplicity in classification. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.
- Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21-41.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
- Ustun, B., Spangher, A., and Liu, Y. (2019). Actionable recourse in linear classification. *FAT\**.
- Vasicek, O. A. (2002). The distribution of loan portfolio value. *Risk*, 15(12), 160-162.
- Verbraken, T., Bravo, C., Weber, R., and Baesens, B. (2014). Development and application of consumer credit scoring models using profit-based classification measures. *European Journal of Operational Research*, 238(2), 505-513.

## License

MIT. See [LICENSE](LICENSE).
