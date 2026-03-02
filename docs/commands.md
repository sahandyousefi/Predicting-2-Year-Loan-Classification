# Commands

Examples of the `credit-risk` commands by topic. Every study command runs on synthetic data when no file is given; `credit-risk synthesize data/synthetic.csv` writes a sample for the commands that need one. The studies behind the tables of [results.md](results.md) name their own command, and [cli_reference.md](cli_reference.md) lists every argument.

## Data and training

```bash
credit-risk validate "data/Credit Risk Benchmark Dataset.csv"
credit-risk train --config configs/default.yaml
credit-risk compare --models logistic scorecard hist_gbm xgboost lightgbm
credit-risk compare --models hist_gbm xgboost lightgbm --monotone
credit-risk compare --models logistic hist_gbm mlp stacked
credit-risk compare --models logistic hist_gbm --n-boot 1000
credit-risk gam --models scorecard gam hist_gbm --knots 8 --lam 10
credit-risk text-ablation --signals 0 0.5 1 --dims 8 16
credit-risk low-default --accounts 1500 2500 3000 --defaults 0 1 4 --true-pds 0.0005 0.001 0.002
credit-risk survival --n 20000 --horizons 12 24 36
credit-risk competing-risks --prepay 0.4 --risk-link 0.5 --hidden 1.0
credit-risk reproduce --model logistic --runs 3 --atol 1e-8
credit-risk report --model artifacts/model.joblib --data artifacts/holdout.csv
credit-risk checklist --model artifacts/model.joblib --scoring applicants.csv
```

## Validation

```bash
credit-risk oot data.csv --cutoff 2020-07 --shift 1.0
credit-risk h-measure --lgd-std 0.2 --margin-std 0.03 --prior 0.05
credit-risk off-policy --current 0.08 --proposed 0.15 --explore 0 0.1 0.5
credit-risk pricing --selection 0 1 --max-margin 0.15
credit-risk collinearity --vif-threshold 10 --corr-threshold 0.8
credit-risk conformal holdout.csv --model artifacts/model.joblib --alpha 0.05 0.1
credit-risk power --aucs 0.72 --drops 0.02 0.05 --pds 0.005 0.02 --multipliers 1.5 2
credit-risk segmentation --heterogeneity 0 1 --max-open-credit 5
credit-risk rating-stability --window 12 --step 2 --panel-months 4 --model logistic
credit-risk surrogate --model hist_gbm --depths 1 2 3 4 6 --rules-depth 3
credit-risk reason-stability --models logistic scorecard --noise 0.01 0.05 0.1
credit-risk fairness-mitigation --ratio 0.8
credit-risk proxy-disparity decisions.csv --approved approved --proxy proxy --max-gap 0.05 0.1
credit-risk multicalibration --interactions 0 1 2 --repeats 5
```

## Scoring and monitoring

```bash
credit-risk score applicants.csv scored.csv --model artifacts/model.joblib
credit-risk drift reference.csv current.csv --fail-on-drift
credit-risk expected-performance current.csv --reference artifacts/holdout.csv --model artifacts/model.joblib
credit-risk monitor artifacts/holdout.csv current.csv --thresholds configs/monitoring.yaml
credit-risk challenge holdout.csv --champion prod.joblib --challenger new.joblib
credit-risk sequential --batch-size 200 --k 0.5 --h 4 --lam 0.2 --L 3
credit-risk verify-bundle artifacts/model.joblib --data "data/Credit Risk Benchmark Dataset.csv"
credit-risk benchmark --requests 300 --batch-sizes 10 100 1000
credit-risk commentary reference.csv current.csv --model artifacts/model.joblib
```

## LLM applications

```bash
credit-risk extract-eval --n 500 --provider rules
credit-risk demo-selection --shots 1 2 4 8
credit-risk selective-extract --runs 3 --target 0.99
credit-risk consistency --n 1000 --misstatement-rate 0.3
credit-risk pii-eval --n 500 --hard-rate 0.2
credit-risk noise-robustness --rates 0 0.02 0.05 0.1 0.2 --n 500
credit-risk retrieval-eval --k 3
credit-risk chunking-study --retriever bm25 --budget 120
credit-risk policy-qa --question "When is high utilization referred to an analyst?"
credit-risk policy-qa --question "When is high utilization referred to an analyst?" --claim-cutoff 0.7
credit-risk claim-filter --alpha 0.05 --sizes 100 400
credit-risk context-study --retrievers tfidf bm25 --k 1 2 3 5
credit-risk assistant --question "What is the PD of applicant A0004?" --audit-log audit.jsonl
credit-risk complaints --train-hard-rate 0 --test-hard-rate 1
credit-risk text-fairness --responder unstable biased --rate 0.1
credit-risk affordability --opaque-rate 0.1 --min-proba 0.6
credit-risk notice-attacks --show-misses
credit-risk self-consistency --k 3 5 10 20 --repeats 5
credit-risk notice-es --codes DELINQ UTIL   # --eval for the labeled Spanish set
credit-risk readability --max-grade 8 --min-index 55
credit-risk readability --text "Your income is too low for this amount of credit."
credit-risk injection-mutations --show-misses
credit-risk indirect-injection --show-misses
credit-risk policy-manifest                   # --update approves the current text
credit-risk judge-eval --provider rules --own-author model-a
credit-risk judge-ppi --pass-rate 0.95 --n-reviewed 100 --half-width 0.02
credit-risk prompt-report --task extraction --versions 1 2
credit-risk prompt-report --task extraction --versions 1 2 --sequential --batch 20
credit-risk prompt-power --gains 0 0.05 --discordance 0.1 --n-cases 600
credit-risk prompt-regression                 # --update-lock for new versions
credit-risk canary reference --provider openai --log artifacts/canary.json
credit-risk canary replay --provider openai --log artifacts/canary.json --fail-on-alarm
credit-risk repair-stats --fault-rate 0.3 --max-repairs 2 --repeat 25
credit-risk llm-budget --passes 2 --cache artifacts/llm_cache.sqlite
credit-risk draft-card artifacts/metrics.json --provider rules --output reports/model_card_draft.md
```
