# Methodology

This document describes the statistical design of the project: how the target is defined, how data are split, which features and models are used, how models are compared and turned into decisions, and how they are explained and monitored. Implementation details live in the docstrings of `src/credit_risk`; this document states the reasoning and the assumptions behind them.

## 1. Problem and notation

For applicant $i$ with attribute vector $x_i \in \mathbb{R}^p$, the outcome is $y_i = 1$ if the borrower was 90 or more days past due within two years of observation and $y_i = 0$ otherwise. The quantity of interest is the probability of default

$$\mathrm{PD}(x) = \Pr(Y = 1 \mid X = x),$$

estimated by a model $\hat p(x)$. A lending policy approves an applicant when $\hat p(x) < t$ for a cut-off $t$. Throughout, $n_1$ and $n_0$ denote the numbers of defaulters and non-defaulters in a sample, and $\pi = n_1/(n_0+n_1)$ the sample default rate.

Two properties of $\hat p$ are evaluated separately. Discrimination is the ability to rank defaulters above non-defaulters and is invariant to monotone transforms of $\hat p$. Calibration is the agreement between $\hat p$ and observed default frequencies and is what pricing, provisioning and cost-based cut-offs depend on.

## 2. Data and validation design

**Source.** The Credit Risk Benchmark Dataset has 16,714 borrowers and ten numeric attributes: revolving utilization, age, three counts of past-due episodes (30-59, 60-89 and 90 or more days), debt ratio, monthly income, number of open credit lines, number of real estate loans and number of dependents. There are no application dates, no loan amounts and no free text.

**Validation.** Every input file passes `data.schema.validate_frame`. Hard violations (missing columns, non-numeric types, negative counts, a non-binary target) stop the run. Soft violations (for example ages above 100 or utilization above 10) are logged, because such values occur in real bureau data and removing them silently would change the population.

**Splits.** The default design is a stratified 80/20 train-test split with a fixed seed. Model selection and hyperparameter search only ever see the training part. Cross-validation on the training part uses stratified $K$-fold splits. When hyperparameters are tuned, nested cross-validation (5 outer folds, 3 inner folds) separates selection from evaluation; reporting the inner-loop score instead would be optimistically biased (Varma and Simon, 2006; Cawley and Talbot, 2010). The package records the mean gap between inner and outer AUC as an estimate of that optimism.

**Out-of-time design.** A random split measures sampling error only. In production a model is applied to applicants who arrive after its development window, so it is also exposed to population drift. `evaluation.oot.oot_validation` fits the model on application months before a cut-off month $\tau$, keeps a stratified random holdout from that development window, and evaluates on all months $\ge \tau$. The gap between in-time and out-of-time results, read against the DeLong confidence intervals of each AUC and the PSI of the score, separates the two sources of error. Because the benchmark has no dates, `data.vintage.add_vintage` assigns synthetic months. With drift parameter $\kappa = 0$ the assignment is random; with $\kappa > 0$ rows are ordered by $\kappa z_i + \varepsilon_i$, where $z_i$ is the standardized rank of revolving utilization and $\varepsilon_i \sim N(0,1)$, so later months contain more highly utilized borrowers. The draws come from a random stream separate from the one that generated the attributes, so with $\kappa = 0$ the months are independent of every attribute.

**Synthetic data.** Tests and CI never use the real file. `data.synthetic.make_synthetic` draws a sample with the same schema: correlated delinquency counts from a shared gamma-distributed stress factor, lognormal income and debt ratio, and a logistic outcome whose intercept is solved numerically to hit a requested default rate. The coefficient signs follow the directions seen in the benchmark; their magnitudes are not estimates. Numbers computed on synthetic data are reported only as checks of the code and are labeled as such.

## 3. Features

**Engineered attributes.** With household size $h = \text{dependents} + 1$:

| Feature | Definition |
| --- | --- |
| `debt_per_dependent` | debt ratio $/\, h$ |
| `inc_per_dependent` | monthly income $/\, h$ |
| `credit_to_income` | open credit lines $/\,(\text{income} + 1)$ |
| `late_severity` | $s = n_{30\text{-}59} + 2\,n_{60\text{-}89} + 3\,n_{90+}$ |
| `log_*` | $\log(1+x)$ of income, utilization and debt ratio |

The three delinquency counts have pairwise correlations close to 0.99 in the benchmark. Entering them separately makes logistic coefficients unstable and their signs uninterpretable; the severity score keeps the ordering information in one variable with weights that increase with the depth of delinquency.

**Weight of Evidence.** For the scorecard, each attribute is cut at quantiles into at most ten bins. Bins holding less than 5% of the sample are merged into a neighbour, and adjacent bins are then merged until the default rate is monotonic in the attribute. With $g_b, b_b$ the numbers of non-defaulters and defaulters in bin $b$ and $G, D$ their totals,

$$\mathrm{WoE}_b = \ln\frac{g_b/G}{b_b/D}, \qquad \mathrm{IV} = \sum_b \left(\frac{g_b}{G} - \frac{b_b}{D}\right)\mathrm{WoE}_b .$$

A smoothing constant of 0.5 added to every count prevents infinite values in pure bins. Information Value ranks attributes; values below about 0.02 are conventionally treated as unpredictive (Siddiqi, 2006).

**Text embeddings.** Because the benchmark has no text, a synthetic loan-purpose statement is attached for development (Section 9). `features.text_embedding.TextEmbedder` maps text to $d$ dense features either by latent semantic analysis (TF-IDF on word unigrams and bigrams, then truncated SVD; Deerwester et al., 1990) or by Sentence-BERT embeddings (Reimers and Gurevych, 2019) reduced with PCA. Vocabulary, SVD and PCA are fitted inside the pipeline, so cross-validation folds never see test-fold text.

## 4. Models

**Penalized logistic regression.** The champion is

$$\operatorname{logit} \hat p(x) = \beta_0 + \beta^\top z(x),$$

where $z$ standardizes the engineered features with statistics from the training fold only. Coefficients minimize the class-weighted log loss plus an L1 or L2 penalty with inverse strength $C$ (Tibshirani, 1996). Class weights are balanced, which shifts the intercept; Section 5 explains why calibration is assessed and corrected afterwards.

**Scorecard.** A logistic regression on WoE-encoded attributes is converted to points. With base score $S_0$ at good:bad odds $O_0$ and $\mathrm{pdo}$ points to double the odds,

$$\text{score} = \text{offset} + \text{factor}\cdot\ln(\text{odds}_{\text{good}}), \qquad \text{factor} = \frac{\mathrm{pdo}}{\ln 2}, \qquad \text{offset} = S_0 - \text{factor}\cdot\ln O_0 .$$

The defaults are $S_0 = 600$, $O_0 = 50$ and $\mathrm{pdo} = 20$. Each bin receives integer points, and the total score maps back to a PD.

**Gradient boosting.** Histogram gradient boosting from scikit-learn, XGBoost (Chen and Guestrin, 2016) and LightGBM (Ke et al., 2017) fit additive tree ensembles to the log loss (Friedman, 2001). They capture interactions and non-monotone effects at the cost of a less transparent structure, which Section 7 addresses.

**Monotonic constraints.** For an input $x_j$ with expected direction $c_j \in \{-1, 0, +1\}$ the ensembles can be restricted so that $c_j\,\big(\hat p(x) - \hat p(x')\big) \ge 0$ whenever $x$ and $x'$ differ only in $x_j$ and $x_j > x_j'$. All three libraries enforce this during tree growth by rejecting splits whose child values violate the order and by bounding leaf values. The directions are set by credit judgment: PD is non-decreasing in utilization, debt ratio and delinquency severity, and non-increasing in age and income; the number of open lines, dependents and credit-to-income are left free because their effect is not one-signed. The constraints are verified after fitting by the share of ICE curves, on a quantile grid of each constrained input, that move against $c_j$. A constrained model cannot produce a reason code that contradicts the stated direction, which simplifies review and adverse action explanations at a usually small cost in AUC that the comparison report measures.

**Spline GAM.** A generalized additive model (Hastie and Tibshirani, 1990) keeps the one-curve-per-input structure of the scorecard without fixing the shape of each curve in advance:

$$
\operatorname{logit} P(y = 1 \mid x) = \beta_0 + \sum_{j} f_j(x_j), \qquad f_j(x) = \sum_{k=1}^{K} \beta_{jk} \big(B_k(\tilde x) - \bar B_{jk}\big),
$$

where $\tilde x$ is $x$ clipped to the 1st and 99th training percentiles, $B_1, \dots, B_K$ are cubic B-splines on equally spaced knots spanning the clipped range ($K = 10$ for the default of 8 knots), and $\bar B_{jk}$ is the training mean of $B_k(\tilde x_j)$, which centres every term so that $\frac{1}{n}\sum_i f_j(x_{ij}) = 0$ and the terms are identified. The coefficients minimize the penalized deviance

$$
-2\ell(\beta) + \lambda \sum_j \beta_j^\top D_2^\top D_2\, \beta_j + \epsilon \lVert \beta_{-0} \rVert^2,
$$

with $D_2$ the second-order difference matrix (P-splines; Eilers and Marx, 1996) and $\epsilon = 10^{-6}$ a ridge term that removes the null direction left by centring. The difference penalty does not act on coefficient sequences that are linear in $k$, which correspond to linear functions of $\tilde x$, so $\lambda \to \infty$ recovers logistic regression on the clipped inputs and $\lambda \to 0$ an unpenalized regression spline. The fit is penalized IRLS: with $W = \operatorname{diag}(p_i(1 - p_i))$ and working response $z = \eta + W^{-1}(y - p)$, each step solves $(B^\top W B + S)\beta = B^\top W z$ for the penalty matrix $S$. At convergence $V = (B^\top W B + S)^{-1}$ is used as the Bayesian posterior covariance of $\beta$ (Wood, 2017), giving the pointwise standard error $\sqrt{b(x)^\top V_{jj}\, b(x)}$ of $f_j(x)$, and the effective degrees of freedom of term $j$ is the trace of the $j$-th diagonal block of $V B^\top W B$. An edf near 1 means the data support only a linear effect. A single $\lambda$ is shared by all terms; per-term smoothing parameters selected by REML would adapt better to inputs of different complexity and are left out to keep the estimator in a few lines of linear algebra. Log transforms are excluded from the GAM inputs, since a smooth function of $x$ already covers $\log(1 + x)$ and including both would leave the two terms only jointly identified (Section 14.3).

**Neural network baseline.** `TabularMLP` is a feed-forward network in PyTorch with ReLU layers, dropout and a single logit output, trained on the unweighted log loss with AdamW (Loshchilov and Hutter, 2019) and stopped early on the log loss of a stratified 15% validation split. Numerical inputs either are standardized and clipped at five standard deviations, or use the piecewise linear encoding of Gorishniy et al. (2022): with quantile edges $b_0 < \dots < b_T$ of attribute $x$, component $t$ is $\min\{1, \max\{0, (x - b_{t-1})/(b_t - b_{t-1})\}\}$. The encoding gives the first layer a step-like basis similar to the splits of a tree and makes the network less sensitive to the heavy tails of income and debt ratio. On tabular data of this size, tree ensembles usually match or beat such networks (Grinsztajn et al., 2022); the network is included as a baseline so that the claim is tested on this data rather than assumed.

**Stacked ensemble.** `StackedEnsemble` combines registry models through their out-of-fold predictions (Wolpert, 1992). With $K$ stratified folds, each base model $m$ is fitted on $K - 1$ folds and predicts the remaining one, so every training row receives a prediction $\tilde p_m(x_i)$ from a model that did not see it. The meta-learner is

$$\operatorname{logit} \hat p(x) = w_0 + \sum_m w_m \operatorname{logit} \hat p_m(x), \qquad w_m \ge 0,$$

fitted on the unweighted log loss of the out-of-fold log-odds by bounded L-BFGS. The non-negativity constraint (Breiman, 1996) keeps the result a weighting of models and prevents offsetting weights on base predictions that are almost collinear. Because the meta-learner is fitted on the unweighted log loss, it also removes the intercept shift of base models trained with balanced class weights. The base models are then refitted on all training rows. When one base model is close to the true log-odds, as on the synthetic data, whose generator is linear in the logit, the stack puts almost all weight on it and the gain is in calibration rather than ranking.

**Tuning.** Search spaces cover regularization strength and penalty type for the logistic model, and learning rate, tree size, minimum leaf size, subsampling and L2 regularization for the ensembles. Optuna's tree-structured Parzen estimator (Akiba et al., 2019) maximizes inner cross-validated AUC.

## 5. Evaluation

**Discrimination.** ROC-AUC is the probability that a randomly chosen defaulter receives a higher PD than a randomly chosen non-defaulter. The credit literature reports the Gini coefficient (accuracy ratio) $G = 2\,\mathrm{AUC} - 1$ and the Kolmogorov-Smirnov statistic $\mathrm{KS} = \max_t \lvert F_1(t) - F_0(t)\rvert$, where $F_1$ and $F_0$ are the score distributions of defaulters and non-defaulters (Thomas et al., 2002). PR-AUC and lift and gain tables by score decile complete the picture for the default class.

**Paired comparison.** Two models scored on the same applicants produce correlated AUC estimates. Their difference is tested with the nonparametric method of DeLong et al. (1988), computed with the midrank algorithm of Sun and Xu (2014), which gives the variance of $\widehat{\mathrm{AUC}}_A - \widehat{\mathrm{AUC}}_B$ from the placement values of each observation under both models. When the comparison is made across cross-validation folds instead of on one test set, fold differences $d_1, \dots, d_J$ are tested with the corrected resampled statistic

$$t = \frac{\bar d}{\sqrt{\left(\frac{1}{J} + \frac{n_{\text{test}}}{n_{\text{train}}}\right)\hat\sigma_d^2}}$$

of Nadeau and Bengio (2003), because overlapping training sets make the naive paired $t$-test anti-conservative.

**Sampling uncertainty.** Every reported metric is given with a bootstrap interval. Test-set rows are resampled with replacement within each class, so the number of defaulters is fixed as in the stratified split, and all metrics and all models are evaluated on the same $B$ replicates. For a statistic $\hat\theta$ with replicates $\hat\theta^*_1, \dots, \hat\theta^*_B$ the percentile interval is $[q_{\alpha/2}, q_{1-\alpha/2}]$ of the replicates and the basic interval is $[2\hat\theta - q_{1-\alpha/2},\, 2\hat\theta - q_{\alpha/2}]$ (Efron and Tibshirani, 1993). Approval rate, bad rate among approved applicants and profit per applicant are computed at the cut-off chosen on the full test set and held fixed, so their intervals do not include the variability of choosing the cut-off. For AUC the bootstrap interval agrees closely with the DeLong interval, which the tests check. Intervals of two models on the same applicants overlap more than a paired test would suggest; differences are tested with the paired methods above, not by comparing intervals.

**Calibration.** The Brier score $\frac{1}{n}\sum_i(\hat p_i - y_i)^2$ (Brier, 1950) combines calibration and refinement. Calibration alone is measured on $M$ quantile bins of $\hat p$ by the expected calibration error

$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{n_m}{n}\,\lvert \bar p_m - \bar y_m \rvert$$

and by the Hosmer-Lemeshow statistic $\sum_m (O_m - E_m)^2 / [E_m(1 - E_m/n_m)]$, referred to a $\chi^2_{M-2}$ distribution (Hosmer and Lemeshow, 1980). Miscalibrated models are corrected on held-out data with Platt scaling (Platt, 1999) or isotonic regression (Zadrozny and Elkan, 2002); Niculescu-Mizil and Caruana (2005) show that boosted trees in particular benefit from this step.

**Prior shift.** The benchmark default rate is far higher than in a typical consumer portfolio, and class weighting changes the effective prior further. If the target population has default rate $\pi'$ and the model was calibrated at rate $\pi$, the PD should be adjusted before use by

$$\operatorname{logit} \hat p'(x) = \operatorname{logit} \hat p(x) + \ln\frac{\pi'}{1-\pi'} - \ln\frac{\pi}{1-\pi},$$

which is exact when only the class priors change (Saerens et al., 2002). Rankings, and therefore AUC, Gini and KS, are unaffected. A model fitted with class weights $w_0, w_1$ on a sample with default rate $\pi$ is calibrated to the effective rate $\pi_w = w_1\pi / (w_1\pi + w_0(1-\pi))$, which equals $0.5$ for balanced weights; $\pi_w$, not $\pi$, is the source rate in the adjustment. When the target rate is unknown, it is estimated from unlabeled target scores by the EM procedure of the same paper: starting from $\pi^{(0)} = \pi_w$, PDs are adjusted to $\pi^{(t)}$ and $\pi^{(t+1)}$ is set to their mean, until the rate stops changing. The fixed point is the maximum likelihood estimate of the target prior under the prior-shift assumption. After adjustment, calibration in the large is checked by $z = (O - E)/\sqrt{\sum_i \hat p_i(1-\hat p_i)}$, the standardized difference between observed and expected defaults. The test assumes independent defaults, so in a portfolio with correlated defaults it rejects too often.

## 6. Decision layer

Let a performing loan earn net margin $m$ and a defaulted loan lose $\mathrm{LGD}$, both as fractions of exposure at default $\mathrm{EAD}$. The expected value of approving applicant $x$ is

$$\mathbb{E}[\text{gain} \mid x] = \mathrm{EAD}\,\big[(1 - \mathrm{PD}(x))\,m - \mathrm{PD}(x)\,\mathrm{LGD}\big],$$

which is positive exactly when $\mathrm{PD}(x) < \mathrm{PD}^* = m / (m + \mathrm{LGD})$. With calibrated PDs, $\mathrm{PD}^*$ is the optimal cut-off. Because calibration is never perfect, the package also evaluates the empirical profit curve $\Pi(t) = \frac{1}{n}\sum_i \mathbb{1}[\hat p_i < t]\, \mathrm{gain}_i$ over a grid of cut-offs and reports the approval rate and the bad rate among approved applicants at its maximum. The default values $m = 0.08$, $\mathrm{LGD} = 0.45$ and $\mathrm{EAD} = 1$ in `configs/default.yaml` are illustrative assumptions, not estimates, and the chosen cut-off is only as good as they are.

**Uncertainty-aware decisions.** A point PD says nothing about how well the data support it. Two distribution-free methods are fitted on a calibration sample that is not used for training, and both are valid when calibration and test applicants are exchangeable.

*Mondrian conformal prediction* (Vovk et al., 2005) uses the nonconformity scores $a_0 = \hat p$ for label 0 and $a_1 = 1 - \hat p$ for label 1. With $n_c$ calibration applicants of class $c$, the p-value of label $c$ for a new applicant is

$$\pi_c = \frac{\#\{i : y_i = c,\ a_{c,i} \ge a_c\} + 1}{n_c + 1},$$

and the prediction set at level $\alpha$ is $\Gamma^\alpha = \{c : \pi_c > \alpha\}$. Because calibration is done within each class, $\Pr(y \in \Gamma^\alpha \mid y = c) \ge 1 - \alpha$ for both classes, so the guarantee is not carried by the majority class. The set gives a three-way rule: approve when $\Gamma^\alpha = \{0\}$, decline when $\Gamma^\alpha = \{1\}$, and refer to an underwriter when the set contains both outcomes or is empty. The referral rate at a given $\alpha$ is a direct measure of how much of the population the model cannot separate.

*Inductive Venn-Abers prediction* (Vovk and Petej, 2014) adds the test score $s$ to the calibration scores twice, once with label 0 and once with label 1, fits an isotonic regression to each extended sample and evaluates both at $s$. The result is an interval $[p_0, p_1]$ that contains a calibrated probability in the sense of Venn predictors. The single estimate $p = p_1 / (1 - p_0 + p_1)$ minimizes the worst-case log loss over the interval (Vovk et al., 2015). The interval is narrow where many calibration applicants have similar scores and wide in sparse regions, typically the extreme scores, which is where a fixed PD is least reliable. Isotonic regression depends only on the order of the scores, so each fit is cached on the position of $s$ among the calibration scores.

**Pricing.** With the margin $m$ as a decision, the expected profit of an offer to an applicant with PD $p$ is

$$
\Pi(m, p) = a(m, p)\,\{m - (m + \mathrm{LGD})\,q(m, p)\},
$$

where $a(m, p)$ is the probability that the offer is taken and $q(m, p)$ the PD of the applicants who take it (Phillips, 2018). The cut-off rule above is the case of a fixed $m$ with $a$ constant and $q = p$. An applicant is approved if some permitted margin has a positive profit, and is offered the margin with the highest. If applicants who accept high prices are riskier than others with the same score, $q(m, p) > p$ and $q$ increases in $m$ (Stiglitz and Weiss, 1981); setting $q = p$ then overstates profit most where the margin is highest.

Both functions are logistic regressions on $\operatorname{logit} p$ and $m$, the first on all offers and the second on the loans that were taken. They need offers in which the margin varies at random between applicants with the same score. In a portfolio priced by a formula, the margin is a function of $p$, and its effect cannot be separated from that of risk; the fit refuses such data. The coefficient of $m$ in $q$ is a joint effect: it includes any increase in default caused by the higher payment itself, which a price test alone cannot separate from selection (Karlan and Zinman, 2009) but which enters the profit in the same way.

The model has one period, one loan size and no response of competitors. Margins that depend on the PD also depend on every input of the PD model, so they need the same fairness review as approvals, and state usury limits or internal caps enter through the largest permitted margin.

## 7. Explainability

**Attributions.** For the logistic model and the scorecard, exact Shapley values of the log-odds have the closed form $\phi_j(x) = \beta_j\,(z_j(x) - \mathbb{E}_{\text{bg}}[z_j])$, with the expectation taken over a background sample from the training data. For tree ensembles, TreeSHAP computes Shapley values in polynomial time (Lundberg and Lee, 2017; Lundberg et al., 2020). In both cases $\sum_j \phi_j(x)$ equals the model's log-odds minus the base value, and the tests check this additivity.

**Reason codes.** Attributions of engineered features are summed back to the borrower attribute they come from (for example `log_rev_util` and `rev_util` to utilization), so that a notice never cites a transformed variable. For a declined applicant, the attribute groups with the largest positive contributions to the PD, up to four, become the principal reasons required in adverse action notices under Regulation B.

**Effect shapes.** Partial dependence and individual conditional expectation curves (Goldstein et al., 2015) show how the predicted PD changes along a grid of one attribute while the others are held at observed values. The spread of centred ICE curves indicates interactions. They are also used to check that the PD does not increase with age above 62, which Regulation B would treat as assigning a negative value to an elderly applicant.

### 7.1 Counterfactual explanations and recourse

For a declined applicant with raw attributes $x_0$ and model PD $f(x_0) \ge t$, a counterfactual is a point $x$ with $f(x) < t$. Following Wachter et al. (2018) it should be close to $x_0$, and following Ustun et al. (2019) it should be reachable: the feasible set is $A(x_0) = \{x : x_j = x_{0j}\ \text{for immutable}\ j,\ \ s_j(x_j - x_{0j}) \in [0, \ell_j]\ \text{for actionable}\ j\}$, where $s_j \in \{-1, +1\}$ is the allowed direction and $\ell_j$ a bound on the change. The cost is $c(x) = \sum_j |x_j - x_{0j}|/\sigma_j$ with a typical spread $\sigma_j$ per input. The search problem is

$$
\min_{x \in A(x_0)} c(x) \quad \text{subject to} \quad f(x) < t.
$$

Age, dependents, the three delinquency counts and real estate loans are immutable; age is also a prohibited basis under ECOA, so a counterfactual that changes it could not be offered as advice. Utilization, debt ratio and the number of open lines may only decrease, and income may rise by at most 30%. Because $f$ is any fitted pipeline, the problem is solved approximately by greedy search: from the current point, each actionable input is moved one step in its allowed direction, and the move with the largest decrease of $f$ per unit of added cost is kept, until $f(x) < t$, no move helps, or a step limit is reached. A pruning pass then resets each changed input to its original value, the most expensive first, whenever the PD stays below $t$. The result is minimal in the sense that no single change can be undone, but it is not guaranteed to be the global minimum of $c$; for linear models the exact problem is an integer program (Ustun et al., 2019). When no point is found the applicant has no recourse within the bounds, which is itself a finding to report: it usually means the decline rests on immutable history.

### 7.2 Stability of reason codes

Let $R(x; f) = (r_1, \dots, r_k)$ be the ordered reason codes of applicant $x$ under model $f$, the attribute groups with the $k \le 4$ largest positive contributions. Two perturbations are studied. Input noise replaces each continuous attribute (income, utilization, debt ratio) by $x_j e^{\sigma z_j}$ with independent $z_j \sim N(0,1)$; integer counts and age are left fixed because noise on them is not plausible. Model noise replaces $f$ by $f^{(b)}$, fitted on the $b$-th bootstrap resample of the training data, while the attribution background is kept fixed so that only the model changes. For a reference list $R$ and a perturbed list $R'$ the reported statistics are the first-reason agreement $\mathbb{1}\{r_1 = r'_1\}$, the Jaccard index $|R \cap R'| / |R \cup R'|$ of the unordered sets, and exact agreement $\mathbb{1}\{R = R'\}$, each averaged over applicants and repetitions.

Instability is expected where contributions are close. With $\phi_{(1)} \ge \phi_{(2)}$ the two largest positive group contributions, the gap $g = \phi_{(1)} - \phi_{(2)}$ bounds how far the attributions must move before the first reason changes, so agreement is also tabulated by quantile of $g$. On synthetic data the first reason is stable under 5% noise for both linear models, while bootstrap refits change the full ordered list for most applicants; the changes are concentrated in the lower-ranked reasons and in the lowest tercile of $g$. A practical rule follows: when $g$ is small, the first two reasons should be treated as equally principal, and the order presented to the applicant should not be read as a ranking of importance.

### 7.3 Interaction strength

Reason codes and partial dependence plots describe one input at a time, which is complete only for a model additive on the log-odds scale. For the boosted model, $f$ on the log-odds scale and centred partial dependence functions $PD_j$, $PD_k$ and $PD_{jk}$ evaluated at the sample points, Friedman and Popescu (2008) measure the interaction of inputs $j$ and $k$ by

$$
H^2_{jk} = \frac{\sum_i \left[PD_{jk}(x_{ij}, x_{ik}) - PD_j(x_{ij}) - PD_k(x_{ik})\right]^2}{\sum_i PD_{jk}(x_{ij}, x_{ik})^2},
$$

the share of the variance of the joint effect not explained by the two separate effects. Each partial dependence averages the model over the other inputs of the same $m$ sampled rows, so a pair costs $m^2$ predictions. The statistics are computed on the raw inputs, with the engineered ratios and logarithms derived inside the model, because pairing an input with its own transform would measure a functional dependence, not an interaction.

Two properties make $H$ hard to read on its own. The ratio is large when both the joint and the separate effects are small, as for an input the model barely uses, so inference relies on the unnormalized $H^{\mathrm{abs}}_{jk} = \{m^{-1}\sum_i [PD_{jk} - PD_j - PD_k]^2\}^{1/2}$ in log-odds units. And a flexible model fitted to data without interactions still shows some, from sampling noise and from partial dependence evaluated at input combinations that do not occur. The reference distribution therefore comes from a parametric bootstrap under no interaction: an additive boosting model, with one input per tree, is fitted to the data, outcomes are drawn from it $B$ times, the boosted model is refitted on each draw and $H^{\mathrm{abs}}$ is recomputed. A pair is flagged when $H^{\mathrm{abs}}$ exceeds $\bar h_0 + t_{B-1,\,1-\alpha/P}\, s_0 \sqrt{1 + 1/B}$, the Bonferroni-corrected upper limit of a prediction interval for one more draw, with $\bar h_0$ and $s_0$ the mean and standard deviation of the $B$ draws for that pair and $P$ the number of pairs. A flag says the interaction is unlikely to be noise, not that it is large; the size is read from $H^{\mathrm{abs}}$.

## 8. Fairness and monitoring

**Fairness.** Age is the only protected attribute in the data. Applicants are grouped into the bands under 25, 25-34, 35-44, 45-54, 55-61 and 62 and over. For each band the report gives the approval rate, the disparate impact ratio against the band with the highest approval rate (the four-fifths rule flags ratios below 0.8), and the approval rate among applicants who did not default. The difference of the last quantity between bands is the equal opportunity gap of Hardt et al. (2016) in a lending setting. These are descriptive statistics on one sample; they do not establish or exclude disparate treatment, and proxy effects for other protected attributes cannot be measured with this data. Section 8.1 shows what can be said when a probability of membership is available.

**Mitigation and its cost.** With PD $\hat p$, group $g$ and cut-offs $t_g$, the decision is to approve when $\hat p < t_g$. The unconstrained policy uses one cut-off $t^*$ that maximizes realized profit on a calibration sample. Two post-processing families are compared with it (Hardt et al., 2016). A floor rule keeps $t^*$ for every group whose approval rate $a_g(t^*)$ is at least $\rho \max_h a_h(t^*)$ and raises $t_g$ for the others to the smallest value that meets the floor, with $\rho = 0.8$ for the four-fifths rule; the equal opportunity floor applies the same rule to the approval rate among non-defaulters with $\rho = 0.95$. When PDs are calibrated, every applicant added above $t^*$ has a negative expected margin, so the smallest change is also the cheapest. A parity rule gives every group the same rate $r$ (approval rate for demographic parity, non-defaulter approval rate for equal opportunity) by setting $t_g$ to the $r$-quantile of the group's PDs, and searches $r$ for the largest profit. Reweighing (Kamiran and Calders, 2012) is a pre-processing alternative that keeps one cut-off: each training observation in cell $(g, y)$ receives weight $w(g, y) = P(g)P(y)/P(g, y)$, under which group and outcome are independent in the weighted sample. All cut-offs are chosen on the calibration sample and evaluated on a separate test sample, and the cost of a constraint is the fall in realized profit per applicant against $t^*$ on the test sample. A floor met exactly on the calibration sample can be missed slightly on the test sample, which is the estimation error a deployed rule would also carry.

Group-specific cut-offs treat applicants differently by a protected attribute, which Regulation B permits for age only in narrow cases. The analysis therefore quantifies a trade-off for a credit committee; it is not a recommendation to deploy group-specific cut-offs. On the synthetic data, where the generator makes the youngest band markedly riskier, the four-fifths floor is the cheapest intervention and the parity rules cost two to three times as much.

**Stability.** With reference bin shares $e_k$ (quantile bins from the development sample) and current shares $a_k$, the population stability index is

$$\mathrm{PSI} = \sum_{k} (a_k - e_k)\ln\frac{a_k}{e_k}.$$

It is computed for each input (characteristic stability) and for the PD. Values below 0.1 are read as stable, 0.1 to 0.25 as moderate shift and above 0.25 as significant (Siddiqi, 2006).

**Champion-challenger.** A candidate model replaces the champion only after a paired evaluation on the same labeled out-of-sample applicants, with each model at its own cut-off. Three conditions must hold: the DeLong lower confidence bound of $\mathrm{AUC}_{\text{challenger}} - \mathrm{AUC}_{\text{champion}}$ exceeds $-\delta_{\mathrm{AUC}}$, the paired bootstrap upper bound of the Brier score difference stays below $\delta_B$, and the bootstrap lower bound of the profit difference per applicant is positive. The first two are non-inferiority tests; the third requires a demonstrated business gain. The swap-set table reports the bad rate of applicants the challenger would newly approve and newly decline.

Before outcomes exist, the challenger runs in shadow in the scoring service on live applicants. Agreement on decisions is summarized by Cohen's kappa, $\kappa = (p_o - p_e)/(1 - p_e)$, where $p_o$ is the observed agreement and $p_e = a_1 a_2 + (1 - a_1)(1 - a_2)$ the agreement expected from the approval rates $a_1$ and $a_2$ alone (Cohen, 1960), together with the swap-in and swap-out counts and the Spearman correlation of the PDs. These statistics describe how much would change, not whether it would be better: a challenger with high agreement can still be worse on the swap set, which only the outcome tests above can show. Their purpose is to size the swap set, to decide how long the shadow period must run for the swap set to contain enough defaults, and to catch a challenger that differs for operational reasons, such as a feature computed differently in production.

### 8.1 Disparity without the protected attribute

Let $A \in \{0, 1\}$ be membership of a protected group that is not recorded, $D$ the approval, $\pi = \Pr(A = 1)$, and $q(z) = \Pr(A = 1 \mid Z = z)$ a proxy from surname and address (Elliott et al., 2009; CFPB, 2014). The quantity of interest is

$$
\delta = \Pr(D = 1 \mid A = 1) - \Pr(D = 1 \mid A = 0) = \frac{J - \pi \Pr(D = 1)}{\pi(1 - \pi)}, \qquad J = \Pr(D = 1, A = 1).
$$

Everything except $J$ is known. The *threshold* estimate assigns each applicant with $q \ge 0.5$ to the group. The *weighted* estimate $\hat\delta_w$ counts each applicant in both groups with weights $q$ and $1 - q$, which sets $J = \mathbb E[q(Z) D]$ and gives

$$
\hat\delta_w - \delta = -\frac{\mathbb E[\operatorname{Cov}(A, D \mid Z)]}{\pi(1 - \pi)}
$$

(Chen et al., 2019). It is right only if the groups are approved at the same rate among applicants with equal $z$. That condition concerns the one thing that is not observed, so neither a larger sample nor a better fit can support it.

**Bounds.** With $d(z) = \Pr(D = 1 \mid Z = z)$, the Fréchet inequalities give

$$
\mathbb E[\max\{0,\, d(Z) + q(Z) - 1\}] \le J \le \mathbb E[\min\{d(Z),\, q(Z)\}],
$$

and each limit is reached by some relation that fits the data, so the resulting interval for $\delta$ cannot be improved without a further assumption (Kallus et al., 2022). If the approval gap between the groups at equal $z$ is at most $\Gamma$, then $J(z)$ also lies within $q(z)\,d(z) \pm \Gamma\, q(z)\{1 - q(z)\}$. The *breakdown gap* is the smallest $\Gamma$ at which the interval contains zero. It turns the question of whether the estimate can be trusted into whether a gap of that size is plausible, which a fair lending analyst can judge. Since the adverse impact ratio is increasing in $\delta$ for given $\pi$ and $\Pr(D = 1)$, the same limits apply to the four-fifths rule.

**Estimation.** Cells are 20 quantile bands of $q$. Conditioning on a band and not on $z$ loses information, so the bounds stay valid and become wider. Finer cells have noisy approval rates, and because the limits are convex and concave in $d$, noise makes the interval too narrow. Intervals for the bounds come from a bootstrap over applicants.

**Assumptions.** The proxy must be calibrated for the applicants of the lender. Surname and census tables are calibrated for residents, and a group that applies less often than its share violates the condition; the bounds do not protect against this. One binary group is treated at a time. A disparity in approval rates is a starting point for review and does not by itself establish discrimination.

## 9. Text features and the ablation design

The synthetic purpose statement for applicant $i$ is generated from one of eleven categories $k$ with probability

$$\pi_{ik} \propto p_k \exp\{\gamma\, s_k\,(2y_i - 1)\},$$

where $p_k$ is a prior share, $s_k$ a risk shift (negative for home improvement or car purchase, positive for overdue bills or emergencies) and $\gamma \ge 0$ the signal strength. A short qualifier about income or payment history is added with a probability that also depends on $y_i$ through $\gamma$. Because the text is conditioned on the outcome and not on the structured attributes, it carries information that the structured features do not, and the amount of that information is controlled by $\gamma$.

The ablation fits structured-only, text-only and combined pipelines on identical repeated stratified $K$-fold splits and tests the fold AUC differences against the structured baseline with the corrected resampled $t$-test. The case $\gamma = 0$ is a negative control: a well-specified pipeline must show no significant gain. The design demonstrates the method and guards against leakage; it does not estimate the value of text on real applications, which would require real application text and a time-ordered validation sample.

## 10. Assumptions and limitations

- The two-year outcome window is taken as given by the dataset; censoring and early closure are not observed.
- Without application dates the out-of-time design can only be exercised on synthetic vintages. Performance on real later vintages is likely to be lower, and production use requires out-of-time validation on dated data.
- The benchmark default rate is not representative, so PDs need the prior-shift adjustment above and recalibration on the target population.
- Only approved and booked accounts have outcomes. Rejected applicants are missing from the benchmark, so the model is fitted on a selected population. Reject inference (Section 11) is studied on synthetic applicants only.
- LGD, EAD and margin are constants set by assumption. In practice they vary by applicant and product.
- The text field and the credit policy used by the LLM layer are written for this project and are not real data.

## 11. Reject inference

Let $A \in \{0, 1\}$ indicate approval by the historical policy, so that $y$ is observed only when $A = 1$. A model fitted on approved applicants (known good/bad, KGB) estimates $\Pr(y = 1 \mid x, A = 1)$, which equals the target $\Pr(y = 1 \mid x)$ when selection is missing at random given the model inputs, $A \perp y \mid x$. Five methods are implemented:

- *KGB*: logistic regression on approved applicants.
- *Reweighting*: approved applicants weighted by $1/\hat\Pr(A = 1 \mid x)$ from a logistic approval model, with weights capped to limit variance. It targets the through-the-door population and is consistent under missing at random.
- *Fuzzy augmentation*: each reject enters twice, as bad with weight $\hat p_{\text{KGB}}(x)$ and as good with weight $1 - \hat p_{\text{KGB}}(x)$.
- *Hard cut-off augmentation*: rejects with $\hat p_{\text{KGB}}$ above a cut-off are labeled bad and the rest good.
- *Parceling*: rejects are grouped into quantile bands of $\hat p_{\text{KGB}}$ and labeled bad at random with probability $\min(1, k\,\bar p_b)$, where $\bar p_b$ is the band mean and $k \ge 1$ an inflation factor (Siddiqi, 2006).

The first four use only $x$ and the observed outcomes, so if the old policy used information $h$ that is absent from the data and related to $y$ (missing not at random), none of them can remove the bias; parceling removes it only to the extent that $k$ is chosen correctly, and $k$ cannot be estimated without outcomes for rejects (Hand and Henley, 1993; Crook and Banasik, 2004). The synthetic through-the-door generator makes the mechanism explicit. The old policy ranks applicants by a linear score of delinquency, utilization and income plus $0.7\,h$, with $h = \eta(2y - 1) + \varepsilon$, and approves a fixed share; $\eta = 0$ gives missing at random and $\eta > 0$ missing not at random. Since the outcomes of rejects are kept for evaluation, each method is scored against the truth on a holdout of all applicants. The study supports the usual practical conclusion: reject inference is a sensitivity analysis, and the reliable remedies are outcome data on rejects, from a bureau or from a small randomized approval test below the cut-off.

## 12. Time to default

Let $T \in \{1, 2, \dots\}$ be the month of default and $C$ the month an account leaves observation for another reason (prepayment, closure or the end of the data). We observe $D = \min(T, C)$ and $\delta = \mathbb{1}\{T \le C\}$. The discrete-time hazard is $h(t \mid x) = \Pr(T = t \mid T \ge t, x)$ and the survival function $S(t \mid x) = \prod_{s \le t}\{1 - h(s \mid x)\}$. With non-informative censoring the likelihood of account $i$ is

$$
L_i = h(D_i \mid x_i)^{\delta_i}\{1 - h(D_i \mid x_i)\}^{1 - \delta_i} \prod_{s < D_i}\{1 - h(s \mid x_i)\},
$$

which is the likelihood of independent Bernoulli outcomes on the expanded person-period rows $(i, s)$, $s = 1, \dots, D_i$, with outcome 1 only in month $D_i$ when $\delta_i = 1$ (Allison, 1982). The model is therefore an ordinary logistic regression on those rows:

$$
\operatorname{logit} h(t \mid x) = \alpha_{k(t)} + x^\top \beta,
$$

where $k(t)$ maps month $t$ to one of the intervals $(0, 3], (3, 6], \dots, (24, 36]$. The interval effects are coded as contrasts against the first interval, so the L2 penalty on $\beta$ leaves the baseline almost unpenalized. The cumulative PD at horizon $H$ is $1 - S(H \mid x)$; a 12-month PD and a lifetime PD come from the same fit, which is what IFRS 9 staging and CECL need (Banasik et al., 1999; Bellotti and Crook, 2009).

Two binary shortcuts are common when the target is "default within 24 months". Dropping accounts censored before month 24 keeps every early default but only the survivors who stayed, so the PD is biased upwards. Counting them as non-defaults biases it downwards. The bias grows with the censoring rate and does not affect ranking much, which is why it is easy to miss if only AUC is reported.

The benchmark has no dates, so `data/survival.py` simulates monthly histories. The true hazard is $\operatorname{expit}\{\alpha + \log b(t) + \eta(x)\}$, with a hump-shaped baseline $b(t) = (t/t_p)\exp(1 - t/t_p)$ peaking at $t_p = 9$ months, a linear risk index $\eta$ of standardized attributes, and $\alpha$ solved so that the mean 24-month PD hits a target. Censoring is geometric with a constant monthly rate and administrative at 36 months. The fitted model is compared with the true cumulative PD of each account, the Kaplan-Meier estimator (Kaplan and Meier, 1958), and with Harrell's concordance index (Harrell et al., 1982), the share of comparable pairs in which the account that defaulted earlier has the higher predicted risk. The simulation assumes censoring is independent of risk. Section 12.1 drops this assumption for prepayment.

### 12.1 Default and prepayment as competing risks

A loan ends in month $T$ by cause $J$, default ($D$) or prepayment ($P$). Let $h_j(t \mid x) = \Pr(T = t, J = j \mid T \ge t, x)$ be the cause-specific hazards and $S(t \mid x) = \prod_{s \le t}\{1 - h_D(s \mid x) - h_P(s \mid x)\}$ the probability of still being active. Two probabilities of default by month $t$ can be formed:

$$
F_D(t \mid x) = \sum_{s \le t} S(s - 1 \mid x)\,h_D(s \mid x), \qquad
F_D^{\mathrm{net}}(t \mid x) = 1 - \prod_{s \le t}\{1 - h_D(s \mid x)\}.
$$

$F_D$, the cumulative incidence, is the probability that the loan defaults. $F_D^{\mathrm{net}}$ is the probability that it would default if prepayment were impossible, and it is what the model of the previous section returns when prepaid loans are entered as censored. Since $S(s - 1) \le \prod_{r < s}\{1 - h_D(r)\}$, $F_D \le F_D^{\mathrm{net}}$, with equality only without prepayment. Expected credit loss, provisions and pricing concern loans that can be repaid, so they need $F_D$.

**Estimation.** Each hazard is a person-period logistic regression in which an exit by the other cause ends the observation of the loan (Prentice et al., 1978; Stepanova and Thomas, 2002, for personal loans). Both use the baseline intervals of the previous section. For downstream use the incidence is written as the hazard $\tilde h(t) = \{F_D(t) - F_D(t-1)\}/\{1 - F_D(t-1)\}$, the discrete form of the subdistribution hazard of Fine and Gray (1999), for which $1 - \prod_{s \le t}\{1 - \tilde h(s)\} = F_D(t)$. Functions that accept a hazard then return the incidence without any change. The level is checked against the estimator of Aalen and Johansen (1978), which reduces to one minus Kaplan-Meier with a single cause.

**What the data can identify.** The cause-specific hazards, and therefore $F_D$, are identified from observed exits whether or not the two causes depend on each other. $F_D^{\mathrm{net}}$ is the PD without prepayment only if they are independent given $x$, and the data cannot show whether they are (Tsiatis, 1975). If borrowers know that their finances are improving and refinance, the loans that remain are riskier than their inputs suggest, and $F_D^{\mathrm{net}}$ exceeds even the PD of a portfolio without prepayment.

**Simulation.** `data/competing.py` draws both exits from $\operatorname{logit} h_D = \alpha_D + \log b(t) + \eta(x) + \sigma u$ and $\operatorname{logit} h_P = \alpha_P + \log r(t) - \gamma\,\eta(x) - \sigma u$, with a ramp $r(t) = \min(t/12, 1)$, a link $\gamma$ between low risk and prepayment, and a standard normal factor $u$ that is not in the data. $\alpha_D$ and $\alpha_P$ are solved so that each exit alone would reach a target probability within 24 months.

**Limitations.** Prepayment depends on interest rates, which the simulation does not contain, so its hazard should be refitted or scaled when rates move. Partial prepayment and closure after a missed payment are not modeled. Beyond the fitted window the term structure repeats the last subdistribution hazard, which overstates the incidence, because that hazard falls as loans are repaid.

## 13. Portfolio risk

### 13.1 Master scale and grade calibration

A master scale partitions $[0, 1]$ into grades $g = 1, \dots, G$ with upper bounds $u_1 < \dots < u_G = 1$. The inner bounds are equally spaced in $\log \mathrm{PD}$ between the Basel floor $u_1 = 0.03\%$ and a chosen $u_{G-1}$, so each grade covers about the same relative range of risk. For the accounts in grade $g$, let $n_g$ be the count, $d_g$ the defaults and $\bar p_g$ the mean model PD. Under $H_0$ the grade PD is correct and defaults are independent, $d_g \sim \mathrm{Bin}(n_g, \bar p_g)$. Against the one-sided alternative that $\bar p_g$ understates risk, the exact binomial p-value is

$$
p^{\mathrm{bin}}_g = \Pr(D \ge d_g \mid n_g, \bar p_g),
$$

and the Jeffreys p-value is the posterior probability that the default rate lies below $\bar p_g$ under the Jeffreys prior $\mathrm{Beta}(\tfrac12, \tfrac12)$,

$$
p^{\mathrm{J}}_g = F_{\mathrm{Beta}}\!\left(\bar p_g;\; d_g + \tfrac12,\; n_g - d_g + \tfrac12\right).
$$

The Jeffreys test has close to nominal size even for small $n_g \bar p_g$ (Brown et al., 2001) and is the test applied in supervisory PD back-testing (Basel Committee on Banking Supervision, 2005). A second requirement is that observed default rates do not decrease from one grade to the next among grades with enough accounts. Default correlation inflates the variance of $d_g$ well above the binomial value in a downturn, so both tests reject too often in bad years and too rarely in good ones; a single rejection is a reason to review the grade, and persistent rejections over several years are a reason to recalibrate.

### 13.2 Regulatory capital

In the one-factor model of Vasicek (2002), obligor $i$ defaults when its standardized asset return $A_i = \sqrt{R}\,Z + \sqrt{1-R}\,\varepsilon_i$ falls below $\Phi^{-1}(\mathrm{PD}_i)$, with $Z, \varepsilon_i$ independent standard normal. Conditional on the systematic factor, defaults are independent with probability

$$
\mathrm{PD}_i(z) = \Phi\!\left(\frac{\Phi^{-1}(\mathrm{PD}_i) - \sqrt{R}\,z}{\sqrt{1-R}}\right).
$$

Gordy (2003) shows that in an infinitely granular portfolio the loss rate converges to $\sum_i w_i\,\mathrm{LGD}_i\,\mathrm{PD}_i(Z)$, so its $q$-quantile is obtained by setting $z = \Phi^{-1}(1-q)$ in each term, and the contribution of each exposure depends only on its own parameters. The Basel IRB capital requirement per unit of EAD is the unexpected part of that quantile at $q = 0.999$,

$$
K = \mathrm{LGD}\,\{\mathrm{PD}(\Phi^{-1}(0.001)) - \mathrm{PD}\}\cdot \mathrm{MA},
$$

with $\mathrm{RWA} = 12.5\,K\,\mathrm{EAD}$. The asset correlation is fixed by the supervisor: for other retail exposures $R = 0.03\,w + 0.16\,(1 - w)$ with $w = (1 - e^{-35\,\mathrm{PD}})/(1 - e^{-35})$; for corporates $R = 0.12\,w + 0.24\,(1-w)$ with $w = (1 - e^{-50\,\mathrm{PD}})/(1 - e^{-50})$ and the maturity adjustment $\mathrm{MA} = \{1 + (M - 2.5)\,b\}/(1 - 1.5\,b)$, $b = (0.11852 - 0.05478 \ln \mathrm{PD})^2$; $R = 0.15$ for residential mortgages and $R = 0.04$ for qualifying revolving retail (BCBS, 2006). PDs are floored at 0.03%. The formula assumes a single systematic factor and no name concentration, so it is a regulatory measure rather than an economic capital model; Section 13.3 relaxes granularity by simulation.

### 13.3 Loss distribution by simulation

For exposures $i = 1, \dots, n$ with $\mathrm{EAD}_i$, $\mathrm{LGD}_i$ and correlation $R_i$, scenario $s$ draws $Z_s \sim N(0, 1)$ and independent defaults $D_{is} \sim \mathrm{Bernoulli}\{\mathrm{PD}_i(Z_s)\}$, and the portfolio loss is $L_s = \sum_i \mathrm{EAD}_i\,\mathrm{LGD}_i\,D_{is}$. From $S$ scenarios the package reports $\mathbb{E}L$, $\mathrm{sd}(L)$, $\mathrm{VaR}_q$ as the empirical $q$-quantile, and expected shortfall $\mathrm{ES}_q = \mathbb{E}[L \mid L \ge \mathrm{VaR}_q]$ estimated by the mean of the simulated losses at or above the quantile. ES is coherent in the sense of Artzner et al. (1999), while VaR is not subadditive in general. The number of scenarios below the true quantile is $\mathrm{Bin}(S, q)$, so the order statistics at the $\alpha/2$ and $1 - \alpha/2$ binomial quantiles give a distribution-free interval for $\mathrm{VaR}_q$; at $q = 0.999$ and $S = 10^4$ only ten scenarios lie beyond the quantile, and the interval makes the resulting Monte Carlo error visible. LGD is constant per exposure and independent of the factor; Frye (2000) documents that recovery rates fall in downturns, so this understates tail losses. Plain Monte Carlo is adequate at the 99% level; at 99.9% and beyond, importance sampling on the factor would reduce the variance considerably.

### 13.4 Stress scenarios

A stress scenario changes the distribution of the systematic factor to $Z \sim N(\mu, 1)$ with $\mu < 0$. Since $\sqrt{R}\,(Z - \mu) + \sqrt{1-R}\,\varepsilon$ is standard normal, the unconditional PD under the scenario is

$$
\mathrm{PD}_\mu = \Phi\!\left(\Phi^{-1}(\mathrm{PD}) - \sqrt{R}\,\mu\right),
$$

which equals the average of the conditional PD $\mathrm{PD}(z)$ over $z \sim N(\mu, 1)$ and reduces to $\mathrm{PD}$ at $\mu = 0$. A single parameter therefore moves every exposure in a way that is consistent with its correlation: exposures with higher $R$ react more. Given a target default rate $\pi^\ast$ for the scenario, $\mu$ is the root of $\sum_i w_i\,\mathrm{PD}_{\mu,i} = \pi^\ast$, found by Brent's method; the weights are exposures or counts. The scenario also scales LGD by a factor $\lambda \ge 1$ capped at one, a simple stand-in for the negative correlation between default and recovery rates (Frye, 2000). Stressed expected loss is $\sum_i \mathrm{EAD}_i\,\lambda\mathrm{LGD}_i\,\mathrm{PD}_{\mu,i}$, and stressed capital applies the IRB formula of Section 13.2 to the stressed parameters. A grade migration matrix on the master scale shows how far each grade moves. The method treats the macroeconomy as a single factor; a scenario that hits one segment, such as a fall in house prices for mortgage borrowers only, needs a multi-factor model or segment-specific shifts.

### 13.5 Point-in-time and through-the-cycle calibration

Write $\mathrm{PD}^{\mathrm{TTC}}_i$ for the PD of borrower $i$ averaged over the distribution of the economy and $z_t$ for the systematic factor in period $t$. In the one-factor model the point-in-time PD is

$$
\mathrm{PD}^{\mathrm{PIT}}_{it} = \Phi\!\left(\frac{\Phi^{-1}(\mathrm{PD}^{\mathrm{TTC}}_i) - \sqrt{R}\,z_t}{\sqrt{1-R}}\right),
$$

and averaging over $z_t \sim N(0, 1)$ returns $\mathrm{PD}^{\mathrm{TTC}}_i$. The synthetic generator draws a standard normal risk score $s_i$, sets $\mathrm{PD}^{\mathrm{TTC}}_i = \operatorname{expit}(a + b\,s_i)$ with $a$ solved for a target mean, lets $z_t = \{A \sin(2\pi t/P) + \sigma \eta_t\}/\sqrt{A^2/2 + \sigma^2}$ with $\eta_t$ independent standard normal, and draws outcomes from the PIT PD.

Four estimators are implemented. (i) *TTC calibration*: the log-odds of model PDs are shifted by a constant so that their mean equals the long-run average default rate $\overline{\mathrm{DR}} = T^{-1}\sum_t \mathrm{DR}_t$, the unweighted mean over vintages, which leaves the ranking unchanged. (ii) *Implied factor*: for each vintage $\hat z_t$ solves $n_t^{-1}\sum_{i \in t} \mathrm{PD}^{\mathrm{PIT}}_{it}(\hat z_t) = \mathrm{DR}_t$. (iii) *Asset correlation*: in a large homogeneous portfolio $\Phi^{-1}(\mathrm{DR}_t) = \{\Phi^{-1}(\mathrm{PD}) - \sqrt{R}\,z_t\}/\sqrt{1-R}$, so $v = \operatorname{Var}\{\Phi^{-1}(\mathrm{DR}_t)\} = R/(1-R)$ and $\hat R = \hat v/(1 + \hat v)$; the binomial sampling variance of each $\mathrm{DR}_t$, mapped by the delta method as $\mathrm{DR}_t(1-\mathrm{DR}_t)/\{n_t\,\phi(\Phi^{-1}(\mathrm{DR}_t))^2\}$, is subtracted from $\hat v$ first. Heterogeneous PDs and serial correlation of $z_t$ bias this estimate, and a few cycles of data give a wide interval, which is one reason the supervisor fixes $R$. (iv) *Lagged PIT*: the PIT PD of vintage $t$ uses $\hat z_{t-1}$, because the factor of the current period is not observed when a PD is assigned. The back-test reports, per vintage, the default rate, the mean TTC and PIT PDs and their errors. A TTC PD is unbiased over the full cycle and biased in almost every single period; the lagged PIT PD tracks the cycle to the extent that $z_t$ is persistent, and it would lag turning points in practice. Real rating systems fall between the two philosophies, and the grade migration rate over a cycle is the usual diagnostic of where they lie.

### 13.6 Sensitivity of the cut-off to cost assumptions

The decision layer (Section 6) approves an applicant when $\hat p < t$ and earns $\Pi(t; \theta) = n^{-1}\sum_i \mathbb{1}\{\hat p_i < t\}\,\mathrm{EAD}\,\{m\,(1 - y_i) - \mathrm{LGD}\,y_i\}$ per applicant, with $\theta = (\mathrm{LGD}, m, \mathrm{EAD})$. Let $t^\ast(\theta) = \arg\max_t \Pi(t; \theta)$ on a fixed grid. For assumed values $\theta_0$ and alternative values $\theta$, the regret of keeping the current cut-off is

$$
\mathrm{regret}(\theta) = \Pi(t^\ast(\theta); \theta) - \Pi(t^\ast(\theta_0); \theta) \ge 0.
$$

The grid view reports $t^\ast$, the break-even PD $m/(m + \mathrm{LGD})$, approval rate, bad rate, profit and regret at every combination. The tornado view moves one parameter at a time by $\pm\delta$ and reports the change in profit at $t^\ast(\theta_0)$ and after re-optimizing; the gap between the two is the value of getting that assumption right. EAD multiplies $\Pi$ and leaves $t^\ast$ unchanged, so only LGD and margin can make a cut-off wrong, while EAD changes how much a wrong cut-off costs. Because the regret is usually flat near the optimum, a cut-off that is robust to plausible LGD and margin ranges is often preferable to the point optimum at $\theta_0$.

## 14. Model risk checks

### 14.1 Leakage and sample integrity

Leakage is any information in the inputs that would not be available at the decision date, or any dependence between the development and validation samples that the deployed model will not enjoy (Kaufman et al., 2012). Three screens run on the development split $(\mathcal{D}_{\mathrm{train}}, \mathcal{D}_{\mathrm{test}})$ produced with the training seed and test fraction.

*Single-feature separation.* For each numeric input $x_j$, let $A_j$ be the ROC-AUC of $x_j$ for $y$ on the training rows where $x_j$ is observed. The screen reports $\tilde A_j = \max(A_j, 1 - A_j)$, the sign of the association and the missing rate, and flags $\tilde A_j \ge \tau$ with $\tau = 0.9$ by default. The threshold is set well above the separation of the strongest legitimate bureau attributes in retail credit and is a screening rule, not a test; a flagged input is a prompt to check when the field is recorded.

*Post-outcome fields.* Column names are matched against terms for events that occur after origination (charge-off, write-off, recovery, collection, settlement, status). This catches the most common source of leakage in loan-level extracts and has no statistical content.

*Shared rows.* Write $\mathrm{med}_j$ and $\mathrm{IQR}_j$ for the training median and interquartile range of input $j$, and $z_j = (x_j - \mathrm{med}_j)/\mathrm{IQR}_j$, with missing values set to the median. A test row is an exact duplicate when its input vector equals that of some training row and a near duplicate when it is not exact and $\min_{i \in \mathcal{D}_{\mathrm{train}}} \lVert z - z_i \rVert_2 \le \varepsilon$, with $\varepsilon = 0.05$. A share above 1% of either kind is a finding. Rows whose input vector also occurs with the opposite label are counted over the whole sample; they bound the accuracy any model can reach on those inputs.

### 14.2 Adversarial validation

Let $\mathcal{R} = \{x_i\}_{i=1}^{n_{\mathrm{ref}}}$ be the development sample and $\mathcal{C} = \{x_i\}_{i=1}^{n_{\mathrm{cur}}}$ a scoring sample, with densities $q_{\mathrm{ref}}$ and $q_{\mathrm{cur}}$. Label the rows $d = 0$ and $d = 1$ and fit a classifier for $p(x) = P(d = 1 \mid x)$. Under $H_0: q_{\mathrm{ref}} = q_{\mathrm{cur}}$ no classifier beats chance, so the out-of-fold ROC-AUC of $p$ is a two-sample statistic that is sensitive to differences in the joint distribution, including those that leave every marginal unchanged (Lopez-Paz and Oquab, 2017). The implementation uses $K = 5$ stratified folds and gradient boosting with depth 3 and at least 200 rows per leaf. A shift is reported when the lower end of the 95% DeLong interval exceeds 0.5 and the AUC is at least 0.55. The interval treats the pooled out-of-fold scores as coming from one model and is slightly narrow.

The contribution of input $j$ is the mean over folds of $\mathrm{AUC}_k - \mathrm{AUC}_k^{(\pi_j)}$, where $\pi_j$ permutes input $j$ within the validation fold $k$. The univariate oriented AUC of each input is reported next to it, so a shift carried by one input can be told apart from one that only appears in combination.

By Bayes' rule,

$$
\frac{q_{\mathrm{cur}}(x)}{q_{\mathrm{ref}}(x)} = \frac{p(x)}{1 - p(x)} \cdot \frac{n_{\mathrm{ref}}}{n_{\mathrm{cur}}},
$$

which gives an importance weight for each development row (Shimodaira, 2000). Probabilities are clipped to $[0.05, 0.95]$ and the weights scaled to mean one. The Kish effective sample size $n_{\mathrm{eff}} = (\sum_i w_i)^2 / \sum_i w_i^2$ (Kish, 1965) measures how much information about the scoring population the weighted development sample retains. Reweighting corrects covariate shift only where the two supports overlap and assumes $P(y \mid x)$ is unchanged; it cannot detect or correct concept drift, for which outcomes on the new population are required.

### 14.3 Multicollinearity

Write $Z$ for the $n \times p$ matrix of standardized inputs, with missing values set to the median and constant columns removed. For input $j$, let $R_j^2$ be the coefficient of determination of the least-squares regression of $z_j$ on the other $p - 1$ columns. The variance inflation factor

$$
\mathrm{VIF}_j = \frac{1}{1 - R_j^2}
$$

is the factor by which the sampling variance of the $j$-th coefficient in a linear model exceeds its value under orthogonal inputs (Kutner et al., 2005). $\mathrm{VIF}_j \ge 10$ is reported, and $R_j^2 = 1$ to numerical precision gives $\mathrm{VIF}_j = \infty$.

VIF does not say which inputs are redundant with each other. Inputs are therefore clustered by average linkage on $d_{jk} = 1 - |\rho_S(x_j, x_k)|$, with $\rho_S$ the Spearman correlation, and the tree is cut at $d = 0.2$. Spearman rather than Pearson correlation is used because the engineered inputs include log transforms, which preserve rank but not linearity.

The third check compares signs. A logistic regression with $C = 10^4$ is fitted to $Z$, and the sign of each coefficient $\hat\beta_j$ is compared with the expected direction $s_j \in \{-1, 0, +1\}$ used for the monotonic constraints (Section 4) and with the univariate sign $u_j = \operatorname{sign}(A_j - 1/2)$, where $A_j$ is the ROC-AUC of $x_j$ alone. $\operatorname{sign}(\hat\beta_j) \ne s_j$ for $s_j \ne 0$ is a finding; $\operatorname{sign}(\hat\beta_j) \ne u_j$ is reported as a flip. A flip is expected for a suppressor, an input that carries little signal alone but removes noise from a correlated input, and for one of two near-identical transforms, whose coefficients are only jointly identified. Neither case changes discrimination, but both make per-input explanations misleading, since a reason code attributed to `log_debt_ratio` with the wrong sign is offset by `debt_ratio` in the same cluster. The audit therefore reports and does not remove inputs; the remedy, whether dropping a transform, grouping attributions by cluster or constraining signs, is a modeling decision.

### 14.4 Validation checklist

Supervisory guidance divides model validation into the evaluation of conceptual soundness, outcomes analysis and ongoing monitoring (Board of Governors of the Federal Reserve System, 2011). `validation/checklist.py` builds one checklist per training run from the saved bundle, the development sample, the holdout written at training and, when available, a recent sample of applications without outcomes. Every item maps a computed statistic to a status through a fixed threshold and stores the statistic's table, so the checklist is reproducible and each status can be traced.

| Element | Item | Statistic | Status rule (defaults) |
|---|---|---|---|
| Conceptual soundness | CS-1 | Schema errors and warnings | fail on any error, warn on any warning |
| | CS-2 | Leakage audit (Section 14.1) | fail on any finding |
| | CS-3 | VIF, clusters and signs (Section 14.3) | warn on any finding |
| | CS-4 | Largest step of the partial dependence of PD against the expected direction $s_j$ | warn above 0.005 |
| Outcomes analysis | OA-1 | Holdout AUC with 95% DeLong interval | pass if the lower bound $\ge 0.65$, warn if only the estimate is, else fail |
| | OA-2 | Cross-validated AUC minus holdout AUC | warn above 0.03 |
| | OA-3 | Hosmer-Lemeshow p-value and ECE | warn if $p < 0.05$ or ECE $> 0.05$ |
| | OA-4 | One-sided binomial test per rating grade (Section 13.1) | warn on any rejection at 5% |
| Ongoing monitoring | OM-1 | PSI of the score, development against current | warn at 0.1, fail at 0.25 |
| | OM-2 | Largest input PSI | warn at 0.1, fail at 0.25 |
| | OM-3 | Data hash and commit in the run fingerprint | warn on a mismatch or missing commit |

CS-4 evaluates the model, not the data: inputs are moved one at a time on a quantile grid and the engineered features are rebuilt from the moved raw input, so the partial dependence shows the net effect of all terms derived from it. An unconstrained model can follow the expected direction on average and still contain a step against it, which is the case CS-4 is designed to surface; for the linear models it is the observable consequence of the sign problems that CS-3 detects. When no scoring sample is given, OM-1 and OM-2 compare development with the holdout, which only confirms that the split was random. The thresholds are conventions, and a validator may set others; the checklist records the values, so changing a threshold changes a status without hiding the statistic.

### 14.5 Scheduled monitoring

The checklist is built once per training run; the monitoring job of `monitoring/job.py` runs on a schedule after deployment. It compares a current sample with the holdout of the development run for one bundle and grades each check green, amber or red against two limits in `configs/monitoring.yaml`, or `not run` when the data are missing. The overall status is the worst grade among the checks that ran.

| Area | Check | Statistic | Amber, red |
| --- | --- | --- | --- |
| Stability | Largest input PSI | $\max_j \mathrm{PSI}_j$ | 0.10, 0.25 |
| Stability | Score PSI | PSI of $\hat p$ | 0.10, 0.25 |
| Stability | Approval rate change | $\lvert a_{\mathrm{cur}}(t) - a_{\mathrm{ref}}(t)\rvert$ at the stored cut-off $t$ | 0.05, 0.10 |
| Calibration | Excess ECE | $\mathrm{ECE} - \mathbb{E}[\mathrm{ECE} \mid y \sim \mathrm{Bernoulli}(\hat p)]$ | 0.01, 0.03 |
| Calibration | Observed to expected | $\lvert \bar y / \bar{\hat p} - 1 \rvert$ | 0.20, 0.40 |
| Calibration | Hosmer-Lemeshow | p-value, lower is worse | 0.01, 0.001 |
| Discrimination | AUC drop | $\mathrm{AUC}_{\mathrm{ref}} - \mathrm{AUC}_{\mathrm{cur}}$ | 0.03, 0.05 |

ECE is biased upward in finite samples: with ten bins of 300 applicants and default rates near one half, sampling noise alone gives an ECE of about 0.02 for a perfectly calibrated model, so a fixed ECE limit would raise alerts on small samples and miss them on large ones. The job therefore simulates outcomes from the PDs themselves 200 times and grades the excess of the observed ECE over the mean of the simulated values, the noise floor for that sample. The Hosmer-Lemeshow test has the opposite problem: its power grows with the sample size, so at a few thousand rows it rejects departures too small to matter (Paul et al., 2013). Its limits are therefore stricter than the usual 5%, and materiality is judged by the excess ECE and the observed to expected ratio. On 100 synthetic current samples of 3,000 rows from the development population, with the logistic model trained on 4,800 rows of that population, the job graded 94 samples green, 6 amber and none red; under the conventional limits of 0.05 and 0.01 the same samples gave 79 green, 15 amber and 6 red, all six from the Hosmer-Lemeshow test reacting to a small misspecification of the logistic model. Calibration and discrimination need outcomes, which arrive only after the two-year performance window, and are run only when the current sample holds at least 30 defaults and 30 non-defaults; until then the stability checks are the early warning. In the tests a shift in one input is graded red by its PSI and named in the detail, and a change in the default rate with unchanged inputs passes every stability check and is caught by the calibration checks, which is the case that makes outcome-based checks necessary.

`credit-risk monitor` writes `monitoring.md`, `monitoring.json` and the drift and reliability tables, and exits with status 1 when the overall status reaches `--fail-on` (red by default). The workflow `.github/workflows/monitoring.yml` runs it weekly and on demand after verifying the bundle's integrity, adds the report to the job summary and keeps it as an artifact. In this repository it runs on synthetic samples, since the benchmark data are not stored; a production job would read the current sample from the scoring database and the bundle and holdout from the model registry.

### 14.6 Attribution of a change in mean PD

A monitoring report that says the mean PD rose from 0.50 to 0.57 invites the question of which inputs moved it. With the model $f$ fixed, reference sample $A$ and current sample $B$, input groups $G = \{g_1, \dots, g_k\}$ and a coalition $S \subseteq G$, define

$$
v(S) = \frac{1}{|A|\,|B|} \sum_{a \in A} \sum_{b \in B} f\big(x_b^{S}, x_a^{G \setminus S}\big),
$$

the mean PD when the inputs of the groups in $S$ come from the current sample and the rest from the reference sample. Then $v(\emptyset)$ and $v(G)$ are the two sample means, and the Shapley values (Shapley, 1953)

$$
\phi_g = \sum_{S \subseteq G \setminus \{g\}} \frac{|S|!\,(k-|S|-1)!}{k!}\,\big[v(S \cup \{g\}) - v(S)\big]
$$

sum to $v(G) - v(\emptyset)$ by construction. They are the only attribution that is additive, symmetric in groups with equal effect and zero for a group whose swap never changes the mean. For a model linear in its inputs, $\phi_g = \sum_{j \in g} \beta_j (\bar x_{Bj} - \bar x_{Aj})$, the familiar decomposition of a change in mean score; for a nonlinear model the interaction effects are split equally between the groups involved.

Pairing rows of the two samples treats the groups as independent of each other, so inputs that are strongly related, such as the three delinquency counts, are kept in one group, and the grouping should follow the reason code groups so that the attribution speaks the language of the notices. The double sum has $|A|\,|B|$ terms; above a limit it is replaced by the same set of randomly drawn pairs for every coalition, which keeps the attribution exactly additive on those pairs and makes the Monte Carlo error of the differences small, since the same reference rows enter both terms. The method attributes a change in the population only; a change of model between the samples needs its own term, for example by scoring both samples with both models.

### 14.7 Performance before outcomes mature

The discrimination and calibration checks of Section 14.5 need outcomes, which are complete two years after the decision. Let $p_i$ be calibrated PDs of $n$ applicants without outcomes. If $y_i \sim \mathrm{Bernoulli}(p_i)$ independently, the expected default rate is $\bar p$, the expected profit per applicant $\frac{1}{n}\sum_{i \in A}\{m - (m + \mathrm{LGD})\,p_i\}$ over the approved set $A$, and the expected AUC is approximately

$$
\widehat{\mathrm{AUC}} = \frac{\sum_{i \ne j} p_i(1 - p_j)\left[\mathbb 1\{p_i > p_j\} + \tfrac12 \mathbb 1\{p_i = p_j\}\right]}{\sum_{i \ne j} p_i(1 - p_j)},
$$

the ratio of the expected numbers of concordant and of all pairs of a default and a non-default (Bialek et al., 2024). It is computed as a weighted AUC in which each applicant appears as a default with weight $p_i$ and as a non-default with weight $1 - p_i$, less the pairs of an applicant with itself. Drawing outcomes from the PDs gives the range that each realized metric should fall in. With class weights in the fit, scores are not PDs, so they are first calibrated by Platt scaling on the labeled holdout.

An alternative under the same assumption weights the labeled holdout to the new input mix with the density ratios of Section 14.2 and computes the metrics on it. It does not need calibrated PDs, but it needs labeled applicants wherever the new sample has some.

**Reading a change.** For a metric $M$ with holdout value $M_0$, expected value $\hat M$ and realized value $M_1$,

$$
M_1 - M_0 = (\hat M - M_0) + (M_1 - \hat M).
$$

The first term is the effect of the applicant mix and is known at application. The second is what the PDs failed to predict and is known only with outcomes. The distinction matters because AUC depends on the spread of risk in the sample: a pre-screen that removes the worst applicants lowers the AUC of a model that is still right for everyone who remains, and refitting it would change nothing.

**Assumption.** Both estimates require that the relation between inputs and default is the same as in the holdout, that is, covariate shift only. No statistic of unlabeled data can test this. The estimates therefore complement outcome-based monitoring and early indicators such as 30-day delinquency, and do not replace them. The range covers the randomness of outcomes given the PDs. It leaves out the error of the PDs themselves, so in large samples realized values fall outside it more often than the nominal rate.

## 15. Expected credit loss and risk parameters

### 15.1 PD term structure

Section 12 estimates the monthly hazard $h_t(x)$. Lifetime expected credit loss needs the timing of default, not only its probability by one horizon. With $S_0 = 1$ and $S_t = \prod_{s \le t} (1 - h_s)$,

$$
F_t = 1 - S_t, \qquad m_t = S_{t-1} h_t = F_t - F_{t-1}, \qquad \mathrm{PD}_{a,b} = \frac{F_b - F_a}{1 - F_a},
$$

are the cumulative PD, the marginal PD of default in month $t$ seen from today, and the forward PD of default in $(a, b]$ given survival to month $a$. IFRS 9 measures the loss allowance at 12-month expected credit loss for exposures without a significant increase in credit risk and at lifetime expected credit loss otherwise (IASB, 2014), so each account needs $F_{\min(12, M)}$ and $F_M$ for its remaining contractual term $M$. Both come from one fit, and $\sum_{t \le M} m_t = F_M$ holds by construction, which keeps the 12-month and lifetime figures consistent.

The model is fitted on a 36-month window. For $t > 36$ the hazard of month 36 is carried forward, $h_t = h_{36}$, so that $S_t = S_{36}(1 - h_{36})^{t - 36}$. Flat extrapolation is simple and transparent but assumes that the hazard of a seasoned account no longer changes with age; with a hump-shaped baseline that peaks early, it is likely to overstate PD in later years. Rows of the annual table that rely on extrapolated months are flagged so that they are not read as estimates. Within the window, the portfolio mean of $F_t$ is compared with the Kaplan-Meier estimate (Kaplan and Meier, 1958), which uses no covariates and treats censoring the same way; agreement checks the level of the curve, while Harrell's C in Section 12 checks the ranking.

### 15.2 Staging and expected credit loss

Consider an account with $a$ months on book at the reporting date, remaining term $R$, balance $B$, monthly effective interest rate $i$ and loss given default $\mathrm{LGD}$. Conditional on survival to the reporting date, the probability of default in the $k$-th month after it is $q_k = (F_{a+k} - F_{a+k-1})/S_a$, where $F$ and $S$ are evaluated with the attributes observed at the reporting date. For an annuity loan the exposure at the start of month $k$ is the scheduled balance

$$
\mathrm{EAD}_k = B\,\frac{(1+i)^R - (1+i)^{k-1}}{(1+i)^R - 1},
$$

and the expected credit loss over $H$ months is

$$
\mathrm{ECL}_H = \mathrm{LGD} \sum_{k=1}^{\min(H, R)} q_k\,\mathrm{EAD}_k\,(1+i)^{-k}.
$$

The allowance is $\mathrm{ECL}_{12}$ in stage 1, $\mathrm{ECL}_R$ in stage 2 and $\mathrm{LGD} \cdot B$ in stage 3. Discounting at the effective interest rate and taking the expected shortfall over the remaining contractual term follow IFRS 9 (IASB, 2014); prepayment is ignored, which overstates exposure for accounts likely to repay early, and LGD is a constant here and is modeled in Section 15.3.

The standard asks whether the risk of default over the expected life has increased significantly since initial recognition. The comparison must be over the same period: the PD for months $a+1, \dots, a+R$ seen from the reporting date, $\mathrm{PD}^{\mathrm{now}} = \sum_{k \le R} q_k$, against the PD of the same months expected at origination, computed in the same way from the origination attributes. Comparing the current lifetime PD with the full-term PD at origination would mix the passage of time with a change in risk. An account is in stage 2 when

$$
\mathrm{PD}^{\mathrm{now}} \ge \kappa\,\mathrm{PD}^{\mathrm{orig}} \quad\text{and}\quad \mathrm{PD}^{\mathrm{now}} - \mathrm{PD}^{\mathrm{orig}} \ge \delta,
$$

or 30 or more days past due, and in stage 3 at 90 or more days past due. The defaults are $\kappa = 2$ and $\delta = 0.01$. A relative criterion alone moves very low-risk accounts on immaterial changes; an absolute criterion alone is too strict for high-risk accounts, so both are required.

The thresholds are a policy choice with no unique answer, so the package reports the stage 2 share and the total allowance for several values of $\kappa$. On the synthetic loan book the true deterioration of each account is known, and the same table gives the precision and recall of the stage 2 or 3 flag against it. In this book the allowance changes little with $\kappa$: few accounts change stage, and with a hazard that peaks within the first year and balances that amortize, most of their lifetime loss falls in the next 12 months anyway. The cliff between 12-month and lifetime ECL grows with the remaining term and with hazards that peak later.

### 15.3 Loss given default and downturn LGD

For a defaulted account let $C \in \{0, 1\}$ indicate a cure (return to performing status with no loss) and $L \in [0, 1]$ the loss rate otherwise. Realized LGD is $(1 - C)L$, which has a point mass at zero and a continuous part, a shape that a single linear or logistic regression fits poorly. The two-stage model estimates

$$
\pi(x) = \Pr(C = 1 \mid x) = \operatorname{expit}(a_c + x^\top b_c), \qquad \mu(x) = \mathbb{E}[L \mid C = 0, x] = \operatorname{expit}(a_l + x^\top b_l),
$$

and predicts $\{1 - \pi(x)\}\mu(x)$. The first stage is a logistic regression. The second maximizes the Bernoulli quasi-likelihood $\sum_i [L_i \log \mu(x_i) + (1 - L_i)\log\{1 - \mu(x_i)\}]$ over non-cured accounts, which is consistent for $\mu$ whenever the mean is correctly specified, whatever the distribution of $L$ on $[0, 1]$ (Papke and Wooldridge, 1996). The inputs are the log balance at default, months on book, utilization, debt ratio, income and the number of real estate loans. A one-stage fractional logit on realized LGD and the long-run mean are the benchmarks, compared by MAE, RMSE, $R^2$ and mean bias on a holdout, and the cure stage by its AUC.

Default and recovery rates move together over the cycle (Frye, 2000; Altman et al., 2005). Basel requires LGD estimates that reflect economic downturn conditions where these are more conservative than the long-run average (BCBS, 2006). Three estimators are reported, each with a different weakness:

1. *Observed downturn LGD*: the default-weighted mean LGD in the years with the highest default rates (by default the worst 10% of years, at least one). It needs no model but rests on few years and few defaults.
2. *Macro-conditioned model*: the two-stage model refitted with $\Phi^{-1}(\mathrm{DR}_y)$, the probit of the default rate of the account's year, as an extra input, then evaluated for the whole portfolio at the mean default rate of the downturn years. It uses every year to estimate the sensitivity but assumes that the default rate captures the cycle.
3. *Frye-Jacobs link*: if loss rate and default rate depend on the same factor in the one-factor model, the LGD conditional on default rate $\mathrm{DR}$ is $\mathrm{LGD}(\mathrm{DR}) = \Phi[\Phi^{-1}(\mathrm{DR}) - k]/\mathrm{DR}$, with $k = [\Phi^{-1}(\mathrm{PD}) - \Phi^{-1}(\mathrm{PD} \cdot \mathrm{ELGD})]/\sqrt{1 - \rho}$ and expected LGD $\mathrm{ELGD}$ (Frye and Jacobs, 2012). It needs only PD, $\rho$ and ELGD, here the long-run default rate, the moment estimate of $\rho$ from Section 13.5 and the default-weighted LGD, and is evaluated at the downturn default rate and at the 99.9% conditional default rate of the IRB formula. Its sensitivity of LGD to the default rate is fixed by those three numbers, not estimated from recoveries.

In the simulation both stages load on the factor, $\pi$ through $+c_c z$ and $\mu$ through $-c_l z$, and the true expected LGD of the portfolio at the mean factor of the downturn years is the benchmark for all three. The long-run default-weighted average already exceeds the year-weighted average, because downturn years contribute more defaults; the year-weighted figure is reported to make that weighting choice visible.

### 15.4 Long-run default rate and margin of conservatism

IRB PDs are calibrated to the long-run average default rate (LRADR). With yearly default rates $\mathrm{DR}_1, \dots, \mathrm{DR}_T$ and obligor counts $N_t$ there are two candidates, the arithmetic mean $\overline{\mathrm{DR}} = T^{-1}\sum_t \mathrm{DR}_t$ and the pooled rate $\sum_t N_t\,\mathrm{DR}_t / \sum_t N_t$. The EBA guidelines require the arithmetic mean (EBA, 2017), which gives every year the same weight; the pooled rate gives more weight to years of high volume, and a growing portfolio whose recent years are benign would be calibrated too low. Both are reported.

The best estimate is then increased by a margin of conservatism $\mathrm{MoC} = \mathrm{MoC}_A + \mathrm{MoC}_B + \mathrm{MoC}_C$ for data deficiencies, methodological deficiencies and general estimation error (EBA, 2017). Categories A and B depend on deficiencies that only the modeller can identify, such as a window that misses a downturn or a change of default definition, and are inputs. Category C is quantified as

$$
\mathrm{MoC}_C = t_{T_{\mathrm{eff}} - 1,\,\gamma}\,\frac{s}{\sqrt{T_{\mathrm{eff}}}}, \qquad T_{\mathrm{eff}} = T\,\frac{1 - r_1}{1 + r_1},
$$

with $s$ the sample standard deviation of the yearly rates, $r_1$ their lag-one autocorrelation (floored at 0 and capped at 0.9) and $\gamma$ the confidence level, 90% by default. The correction is the variance inflation of the mean of an AR(1) process; without it, a series that moves slowly with the cycle looks more informative than it is. The calibrated PDs are $\operatorname{expit}(\operatorname{logit}\hat p_i + c)$ with $c$ chosen so that their mean equals $\overline{\mathrm{DR}} + \mathrm{MoC}$, and the change in IRB capital (Section 13.2) against calibration to $\overline{\mathrm{DR}}$ alone shows what the margin costs.

The adequacy of the bound is checked by simulation. A long series of yearly default rates is drawn from the one-factor model with the cyclical factor of Section 13.5, the true LRADR is the mean of the conditional PDs over the path, and every contiguous window of 5, 10 and 20 years is treated as an observation period. Coverage is the share of windows whose upper bound reaches the true rate. With an eight-year cycle, windows of at least one cycle give coverage at or above the nominal level, while 5-year windows fall short even with the autocorrelation adjustment: a window that sits in one phase of the cycle is biased, not just noisy. The simulation therefore supports the division of the margin, with $\mathrm{MoC}_C$ for sampling error and a separate $\mathrm{MoC}_A$ when the observation period does not cover a full cycle with a downturn.

### 15.5 Choice of calibration map

Section 5 corrects scores with Platt scaling or isotonic regression; this section chooses between them and a third family. For a score $p \in (0, 1)$ the maps are

$$
\text{Platt: } \operatorname{logit} q = a \operatorname{logit} p + c, \qquad
\text{beta: } \operatorname{logit} q = a \ln p - b \ln(1 - p) + c, \quad a, b \ge 0,
$$

and isotonic regression, the non-decreasing step function that minimizes the squared error to the outcomes (Zadrozny and Elkan, 2002). Platt scaling here acts on the log-odds of the score, as is usual for probabilistic classifiers, rather than on a raw margin as in Platt (1999). Beta calibration (Kull et al., 2017) reduces to it when $a = b$ and to the identity when $a = b = 1$ and $c = 0$, and with $a \ne b$ it can stretch one tail of the score without the other. Its parameters are fitted by logistic regression on the two features $\ln p$ and $-\ln(1 - p)$; if a coefficient comes out negative, which would make the map non-monotone, that feature is removed and the model refitted.

The calibration sample is split into five stratified folds. Each map is fitted on four and predicts the fifth, and the out-of-fold predictions are scored by log loss, Brier score and ECE. Selection uses log loss: it is strictly proper, so the true probabilities minimize it in expectation, and it penalizes confident errors in the tails, where cut-offs and capital are most sensitive. Isotonic regression, with as many free parameters as distinct steps, tends to fit the calibration folds better than it predicts the held-out fold on samples of a few thousand, which cross-validation exposes.

A miscalibrated PD changes decisions only through the cut-off. With margin $m$ and $\mathrm{LGD}$ the rule approves when $q < m/(m + \mathrm{LGD})$, so each map is refitted on the whole calibration sample and the approval rate, bad rate among approved applicants and realized profit per applicant are reported on an independent test sample. Since the three maps are monotone, they rank applicants almost identically, and differences in profit come from where each places the cut-off on the score scale. For a well-specified logistic model, balanced class weights shift every log-odds by about $\operatorname{logit} 0.5 - \operatorname{logit}\pi$ (Section 5); both Platt and beta calibration contain that shift, so on such scores they agree, and beta calibration only pays off when the distortion is asymmetric.

### 15.6 Grades with few defaults

In the best grades a year may bring no default at all, and the observed rate is then no estimate of the PD. Let grades $g = 1, \dots, G$ run from best to worst with $n_g$ accounts and $d_g$ defaults, and assume only that $p_1 \le \dots \le p_G$. The most prudent estimation principle of Pluto and Tasche (2006) takes the largest $p_g$ this ordering allows, which is reached when $p_g = p_{g+1} = \dots = p_G$. Grade $g$ is therefore pooled with all worse grades, $N_g = \sum_{k \ge g} n_k$ and $D_g = \sum_{k \ge g} d_k$, and its bound at confidence $\gamma$ solves

$$
\int_{-\infty}^{\infty} \sum_{i=0}^{D_g} \binom{N_g}{i}\, p(z)^i \{1 - p(z)\}^{N_g - i}\, \varphi(z)\, dz = 1 - \gamma, \qquad p(z) = \Phi\!\left(\frac{\Phi^{-1}(\hat p_g) - \sqrt{\rho}\,z}{\sqrt{1 - \rho}}\right),
$$

where $p(z)$ is the conditional PD of Section 13.2. With $\rho = 0$ this is the upper Clopper-Pearson limit, which for $D_g = 0$ reduces to $1 - (1 - \gamma)^{1/N_g}$. The integral is evaluated on an even grid of 801 points over $[-8, 8]$ and the equation is solved on the probit scale. Where a better grade has an unusual number of defaults the pooled bounds can fall from one grade to the next, and a running maximum restores the order.

The grade bounds hold one at a time under the worst case for each grade, so together they overstate the portfolio. They can be multiplied by a common factor that makes their account-weighted mean equal to the upper bound of the portfolio PD, or to the portfolio default rate, which keeps the ratios between grades.

**Assumptions and limits.** The confidence level is a choice of policy and not an estimate; the capital effect should be shown for more than one level. The asset correlation is assumed, since a low-default sample cannot identify it, and the coverage simulation shows that setting it to zero is the costly error. The method uses one period. With several years the factor is drawn again, with autocorrelation, in each of them, and the bounds tighten; that extension is not implemented. The bounds quantify estimation error and take the place of $\mathrm{MoC}_C$ of Section 15.4 for such grades; adding both would count the same uncertainty twice.

## 16. Model selection and data quality

### 16.1 Expected maximum profit

Applicants are rejected in decreasing order of PD. At cut-off $t$, $R_1(t)$ and $R_0(t)$ denote the fractions of defaulters and of good borrowers rejected, and $\pi_1 = 1 - \pi_0$ the default prior. Rejecting a defaulter avoids the loss fraction $\lambda$ of the loan, and rejecting a good borrower forgoes the return $r$, so the profit per applicant relative to approving everyone is

$$
P(t; \lambda) = \lambda\, \pi_1 R_1(t) - r\, \pi_0 R_0(t).
$$

The loss fraction is uncertain at the time of the decision. Verbraken et al. (2014) give it a distribution $h$ with mass $p_0$ at $\lambda = 0$ (full recovery), mass $p_1$ at $\lambda = 1$ and uniform density $1 - p_0 - p_1$ on $(0, 1)$, and define

$$
\mathrm{EMP} = \int_0^1 \max_t P(t; \lambda)\, h(\lambda)\, d\lambda .
$$

For fixed $\lambda$ the objective is linear in $(R_0, R_1)$, so its maximum lies on a vertex of the upper convex hull of the ROC curve. Vertex $j$ is optimal when $\lambda$ lies between $\lambda_{j-1}$ and $\lambda_j$, with $\lambda_j = r \pi_0 (R_{0,j+1} - R_{0,j}) / \{\pi_1 (R_{1,j+1} - R_{1,j})\}$; the slopes of the hull decrease, so these bounds increase. On each interval the integrand is linear in $\lambda$ and integrates in closed form, and the point masses add $p_1 \max_j P_j(1)$, since the profit at $\lambda = 0$ is zero. The same weights applied to the rejected fraction $\pi_0 R_{0,j} + \pi_1 R_{1,j}$ give the expected rejection rate at the optimal cut-offs.

EMP, unlike AUC, depends on the prior. The benchmark has a much higher default rate than a lending portfolio, so model selection should use the portfolio prior, which reweights the two classes without changing the ROC curve. Intervals and differences between models come from stratified bootstrap samples shared by all models. The default parameters are those of that paper and are assumptions here, like the LGD and margin of the configuration.

### 16.2 Missing data

Let $M_{ij} = 1$ when input $j$ of applicant $i$ is missing. Rubin (1976) distinguishes data missing completely at random (MCAR), where $M$ is independent of all data; missing at random (MAR), where $M$ depends only on observed values; and missing not at random (MNAR), where it depends on the unobserved value. The study draws

$$
P(M_{ij} = 1) = \sigma(a + s\, z_i), \qquad z_i = \Phi^{-1}\!\left(\frac{\operatorname{rank}(v_i)}{n + 1}\right),
$$

with $v$ the value of an always observed input (age) under MAR, the value of input $j$ itself under MNAR, and $s = 0$ under MCAR. The normal score makes the slope comparable across inputs with very different scales, and $a$ is found by root search so that the average probability equals the target rate. The same mechanism is applied to the training and test samples, as it would be to development and scoring data from one process.

Imputation is fitted on the training sample and applied to raw inputs, and the engineered features are derived afterwards. Median imputation replaces a missing value by a constant; it keeps the rank of the observed values but shrinks the association with the outcome. Adding an indicator $M_{ij}$ lets the model give the missing group its own risk, which is what MNAR requires and costs one parameter under MCAR. Iterative imputation regresses each input on the others in turn (van Buuren and Groothuis-Oudshoorn, 2011); it can only recover what the other inputs predict, and a single imputation understates uncertainty, which matters for inference on coefficients rather than for ranking. Gradient boosting treats a missing value as its own branch at each split, an indicator learned per split.

The comparison is made against the same model family fitted on complete data on the same split, so the loss measures the treatment, not the difference between model families. The synthetic generator draws most inputs independently and has no missing values of its own; on real data, where income is more often missing for some segments, the MAR and MNAR cases should be checked by comparing default rates of applicants with and without each value.

### 16.3 Label noise

Let $y$ be the true outcome and $\tilde y$ the recorded one, with flip rates $\rho_0 = P(\tilde y = 1 \mid y = 0)$ and $\rho_1 = P(\tilde y = 0 \mid y = 1)$. When the flips depend on $x$ only through $y$,

$$
\tilde p(x) = P(\tilde y = 1 \mid x) = \rho_0 + (1 - \rho_0 - \rho_1)\, p(x),
$$

an increasing affine function of $p(x)$ whenever $\rho_0 + \rho_1 < 1$. A model that estimates $\tilde p$ well therefore ranks as well as one that estimates $p$, and its PDs can be mapped back by $p = (\tilde p - \rho_0)/(1 - \rho_0 - \rho_1)$ (Natarajan et al., 2013). Two things break this in practice. A logistic model of $\tilde p$ is misspecified, because the affine map of a logistic curve is not logistic, and maximum likelihood then shrinks the coefficients towards zero; inference on coefficients, sign checks and reason codes are affected even when the AUC is not. And the flip rates are rarely known, so the correction is only available as a sensitivity analysis. When the flip probability depends on $x$ itself, for example because records of applicants with short files are less complete, $\tilde p$ is no longer a monotone function of $p$ and both ranking and coefficients are biased in the direction of the noise (Frénay and Verleysen, 2014).

The study draws flips under three mechanisms: symmetric ($\rho_0 = \rho_1 = \rho$), missed defaults ($\rho_0 = 0$, $\rho_1 = \rho$), and feature-dependent with $P(\text{flip}) = \sigma(a + s\,z)$, where $z$ is the normal score of one input and $a$ is solved for a mean of $\rho$, as in Section 16.2. The model is fitted without class weights, so that its PDs are estimates of $\tilde p$, and evaluated on clean test labels against the same model fitted on clean labels of the same split. The coefficient shift is $\lVert \hat\beta - \hat\beta_0 \rVert / \lVert \hat\beta_0 \rVert$ on standardized features.

Suspect labels are found by confident learning (Northcutt et al., 2021). With out-of-fold probabilities $\hat p_i$ from $K$-fold cross-validation, the per-class thresholds are $t_1 = \operatorname{mean}\{\hat p_i : \tilde y_i = 1\}$ and $t_0 = \operatorname{mean}\{1 - \hat p_i : \tilde y_i = 0\}$, and row $i$ is flagged when the probability of the class it does not carry reaches that class's threshold. Rows are also ranked by self-confidence, the probability given to the observed label, so that a reviewer can work from the top of a list of fixed length. Out-of-fold probabilities are needed because a model scored on its own training rows has partly fitted the errors. Detection can only find labels that disagree with the inputs: a missed default on an applicant who looks risky is found, one on an applicant who looks safe is not, and at a low base rate the latter are the majority. Flagged rows are for review against source records, not for relabelling or deletion by rule, since removing hard but correct cases biases the PD downwards.

### 16.4 Predictive multiplicity

Let $\mathcal{M}$ be a set of fitted candidate models and $A(m)$ the AUC of model $m$ on a validation sample. The $\varepsilon$-Rashomon set is $\mathcal{R}_\varepsilon = \{m \in \mathcal{M} : A(m) \ge \max_{m'} A(m') - \varepsilon\}$, the models that a validation exercise could not tell apart from the best one $m_0$ (Breiman, 2001). With decisions $d_m(x) = 1\{p_m(x) \ge c\}$ at a PD cut-off $c$, the measures of Marx et al. (2020) on a test sample are

$$
\text{ambiguity} = \frac{1}{n}\sum_{i=1}^{n} \max_{m \in \mathcal{R}_\varepsilon} 1\{d_m(x_i) \ne d_{m_0}(x_i)\}, \qquad
\text{discrepancy} = \max_{m \in \mathcal{R}_\varepsilon} \frac{1}{n}\sum_{i=1}^{n} 1\{d_m(x_i) \ne d_{m_0}(x_i)\}.
$$

Ambiguity is the share of applicants whose decision depends on which of the equally good models is deployed; discrepancy is the largest share that a switch to any one of them would change. The candidates are generated over hyperparameters and over bootstrap resamples of the training data, so the set reflects both modelling choices and sampling variability. Membership is decided on the validation sample and the measures are computed on a separate test sample, because a set chosen and measured on the same applicants understates disagreement.

A decision can differ for two reasons: the models rank applicants differently, or they rank alike but place the PDs at different levels relative to a fixed cut-off. The second is removed by recalibration and the first is not, so both are reported: the measures above, and the same measures when every member declines the share $q$ declined by $m_0$, its $\lceil qn \rceil$ highest PDs. The per-applicant range $\max_{m} p_m(x) - \min_{m} p_m(x)$ over the set, tabulated by band of $p_{m_0}(x)$, shows where the contested applicants sit; with a smooth model class they are those near the cut-off, which is an argument for a referral band rather than a single threshold.

The measures depend on the candidate set: a richer family or more resamples can only enlarge $\mathcal{R}_\varepsilon$, so ambiguity is a lower bound on the multiplicity of the problem, conditional on the families considered. $\varepsilon$ should be set from the sampling error of the AUC on the validation sample, for example the half-width of its DeLong interval, so that the set contains the models that the data cannot rule out.

### 16.5 Stability of feature selection

A selection procedure applied to $M$ bootstrap samples gives a binary matrix $Z \in \{0,1\}^{M \times d}$ with $Z_{if} = 1$ when feature $f$ is selected in run $i$. With $\hat p_f = \frac{1}{M}\sum_i Z_{if}$, $s_f^2 = \frac{M}{M-1}\hat p_f(1 - \hat p_f)$ and $\bar k = \frac{1}{M}\sum_{i,f} Z_{if}$, the estimator of Nogueira et al. (2018) is

$$
\hat\Phi(Z) = 1 - \frac{\frac{1}{d}\sum_{f=1}^{d} s_f^2}{\frac{\bar k}{d}\left(1 - \frac{\bar k}{d}\right)}.
$$

The numerator is the average variance of the selection indicators and the denominator its value when every run draws a set of size $\bar k$ uniformly at random, so $\hat\Phi$ is 1 when all runs agree, has expectation 0 under random selection, and is defined when set sizes vary, as they do under an L1 penalty or a threshold on Information Value. Pairwise measures such as the Jaccard index lack the correction for chance: two random sets of 9 out of 13 features share about 6, so a Jaccard index near 0.5 can be no better than chance at that size.

The interval for $\hat\Phi$ is a percentile bootstrap over the $M$ runs. It describes the Monte Carlo and sampling uncertainty of the estimate for the given data-generating sample, not the variation across portfolios. The same bootstrap samples are used for every procedure, so differences between procedures are paired.

Instability concentrates where features are redundant. An L1 penalty picks one of a group of correlated features almost arbitrarily, and the choice changes between samples while the fitted risk does not; an Information Value screen is univariate and keeps every member of the group. Both behaviours are visible in the selection frequencies $\hat p_f$, which are reported per feature. Selecting by frequency across resamples, stability selection (Meinshausen and Bühlmann, 2010), or grouping the transforms of one attribute before selection, addresses the first; a correlation-cluster step, as in Section 14.3, addresses the second.

### 16.6 Learning curves

For a model family fitted on $n$ training rows drawn from a population, the expected test AUC is an increasing, concave function of $n$ in most applications. The curve is estimated by fitting the model on stratified subsamples of sizes $n_1 < \dots < n_K$ drawn without replacement from a training pool, evaluating each fit on a fixed test sample, and repeating the draws to obtain a band at every size. The band describes variation over training samples for a fixed test sample; it does not include the sampling error of the test sample, which is common to all sizes.

Discrimination alone hides how a model behaves on small samples, so the calibration slope is reported with it: the coefficient $\beta$ of the recalibration model $\operatorname{logit} P(y = 1 \mid \hat p) = \alpha + \beta \operatorname{logit} \hat p$ (Cox, 1958). A slope below 1 means the PDs are too extreme, the usual signature of overfitting, and it can be severe while the AUC is acceptable. The capacity of each learner is held fixed across sizes (no early stopping, fixed number of trees), so the curve measures the effect of data, not of a size-dependent tuning rule.

The mean AUC is fitted by least squares with the inverse power law $\operatorname{AUC}(n) = a - b\,n^{-c}$, $b, c > 0$ (Figueroa et al., 2012). The asymptote $a$ is the best AUC the family can reach on this population, and $n_\delta = (b/\delta)^{1/c}$ is the size at which the expected gap to it equals $\delta$. These quantities are only meaningful when the observed sizes cover the bend of the curve. When they do not, $a$ and $c$ trade off against each other and the standard error of $a$ from the fit is large; the fit is then reported as not identified, and only projections to sizes close to the largest observed one are used. Learning curves of different families can cross: on samples where the signal is close to additive on the log-odds scale a logistic model leads at every size, while trees overtake it on large samples when the signal has interactions or thresholds (Perlich et al., 2003).

### 16.7 Time-ordered cross-validation

Let the development sample consist of vintages $t = 0, \dots, T - 1$. Random $K$-fold cross-validation estimates the performance of a model fitted on a random $(K-1)/K$ of the sample and applied to the rest, which is the target only when applicants of all vintages are exchangeable. The quantity of interest for a deployed model is the performance on vintages after $T - 1$. The expanding-window scheme mimics it: for $k = k_0, \dots, T - 1$ the model is fitted on vintages $t < k$ and validated on vintage $k$, and the score is the mean over $k$ (Tashman, 2000; Bergmeir and Benítez, 2012). It uses fewer rows per fit than random folds and its early folds rest on short histories, so its estimates are noisier; what it gains is the direction of time.

The difference matters most for choices whose value depends on time. A recency weight $w_i = 2^{-(t_{\mathrm{ref}} - t_i)/h}$, with $t_{\mathrm{ref}}$ the latest training vintage and half-life $h$, trades effective sample size for relevance under drift (Gama et al., 2014). Under random folds the validation rows come from every vintage, so a short half-life is penalized for its smaller effective sample and never rewarded for relevance; under time-ordered folds it is rewarded exactly when the relation between inputs and default is moving.

The study draws vintages from a generator in which two log-odds coefficients move linearly in opposite directions, so the relation changes while the attainable AUC changes less. Each candidate is scored by both schemes on the development vintages and refitted on all of them to obtain the AUC on held-out later vintages. For each scheme the report gives the selected candidate, its future AUC, the regret $\max_j \operatorname{AUC}^{\mathrm{future}}_j - \operatorname{AUC}^{\mathrm{future}}_{\hat\jmath}$, the optimism $\operatorname{AUC}^{\mathrm{cv}}_j - \operatorname{AUC}^{\mathrm{future}}_j$ and the Spearman correlation between the cross-validated and future scores over candidates. Time-ordered folds are still optimistic when drift continues past the development sample, because they measure one-step-ahead performance averaged over the history, while the future sample can lie several steps ahead.

### 16.8 Cost-sensitive training and post-hoc cut-offs

Approving applicant $i$ earns $m_i E_i$ if the loan performs and loses $L_i E_i$ if it defaults; declining earns nothing. With a calibrated PD $p_i$ the expected value of approval is $(1 - p_i)\,m_i E_i - p_i L_i E_i$, which is positive when $p_i < m_i/(m_i + L_i)$. The Bayes decision therefore needs only a calibrated PD and the cost ratio of the applicant; exposure scales both outcomes and drops out of the cut-off, while LGD and margin do not (Elkan, 2001).

The alternative is to put the costs into training. Weighting each training row by the cost of misclassifying it, $L_i E_i$ for a default and $m_i E_i$ for a good loan, and declining when the weighted score reaches 0.5, approximates the same decision rule (Zadrozny et al., 2003): for a correctly specified logistic model, class weights in the ratio $c = L/m$ shift the intercept by $\ln c$, which moves the 0.5 threshold to $m/(m + L)$ on the unweighted scale. Example weights carry applicant-level costs into the fit, which a single cut-off on an unweighted model cannot.

The two routes differ in what they leave behind. The post-hoc route keeps calibrated PDs, so pricing, capital, expected credit loss and monitoring use the same scores as the decision, and a change in LGD or margin changes the cut-off without refitting. The weighted route produces scores that are not probabilities, by design, and its decisions are tied to the costs at training time. With misspecification or limited data the weighted fit can in principle allocate capacity to the region near the decision boundary and improve on it, which is the case the comparison tests. Profit differences are evaluated by a paired bootstrap over test applicants because profit per applicant is heavy-tailed when exposures vary, and a difference of a few percent needs a large test sample to be detected.

### 16.9 H-measure

Let rejecting a good borrower cost $m$ and approving a defaulter cost $\mathrm{LGD}$. Only the share $c = m/(m + \mathrm{LGD})$ matters for the choice of cut-off, and it equals the break-even PD. With the notation of Section 16.1 the normalized loss per applicant is

$$
Q(t; c) = c\,\pi_0 R_0(t) + (1 - c)\,\pi_1 \{1 - R_1(t)\}.
$$

Hand (2009) shows that AUC is a linear function of the expected minimum loss when $c$ is averaged over a distribution that depends on the score distribution of the model itself, so comparing two models by AUC applies different costs to each. The H-measure fixes one density $w$ for all models,

$$
H = 1 - \frac{\int_0^1 \min_t Q(t; c)\, w(c)\, dc}{\int_0^1 \min\{c\,\pi_0, (1 - c)\,\pi_1\}\, w(c)\, dc},
$$

where the denominator is the loss of a rule that rejects everyone or no one. $H$ is 0 for a score without information and 1 for perfect separation.

**Computation.** For fixed $c$ the loss is linear in $(R_0, R_1)$, so the minimum lies on a vertex $j$ of the ROC hull. Moving from vertex $j$ to $j + 1$ pays when $c < \tau_j = \pi_1 \Delta R_{1,j} / (\pi_1 \Delta R_{1,j} + \pi_0 \Delta R_{0,j})$, the observed default rate among the applicants on that edge. The bounds $\tau_j$ decrease along the hull, and vertex $j$ is optimal on $(\tau_j, \tau_{j-1})$. With $w$ the $\mathrm{Beta}(a, b)$ density, the integrals of $w$ and $c\,w$ over an interval are differences of $I_c(a, b)$ and of $\frac{a}{a+b} I_c(a + 1, b)$, with $I_c$ the regularized incomplete beta function, so $H$ is exact for the empirical ROC curve.

**Choice of the cost distribution.** LGD and margin are given independent Beta distributions with the means of the configuration and stated standard deviations. The mean and variance of $c$ are computed on a grid of quantiles and matched by a Beta distribution. The standard deviations are assumptions, and the result should be reported with them. Without cost information, Hand and Anagnostopoulos (2014) propose $\mathrm{Beta}(1 + \pi_1, 1 + \pi_0)$, whose mode is the default rate; it is reported alongside.

**Relation to EMP.** Both criteria average the best achievable outcome over uncertain costs. EMP works in units of the loan, so settings with large losses count for more, while $H$ divides each setting by $m + \mathrm{LGD}$ and weights all values of $c$ by $w$ alone. EMP therefore answers how much profit a model adds, and $H$ how much of the avoidable loss it removes over the plausible range of cut-offs. They can rank models with crossing ROC curves differently, as the binormal example in [results.md](results.md#h-measure-under-the-lending-costs-synthetic-data) shows. Both depend on the prior, which should be that of the portfolio.

### 16.10 Off-policy evaluation of a cut-off

Outcomes exist only for approved applicants, so the profit of a looser cut-off cannot be computed from past decisions unless some applicants above the old cut-off were approved. Let the log contain every applicant $i = 1, \dots, n$ with PD $\hat p_i$, approval probability $e_i$ at the time of the decision, decision $a_i$ and, if $a_i = 1$, profit $r_i = m - (m + \mathrm{LGD})\,y_i$. Declined applicants earn zero, which is known. For current cut-off $t_0$ and proposed cut-off $t_1$ let $\Delta_i = \mathbf 1\{\hat p_i < t_1\} - \mathbf 1\{\hat p_i < t_0\}$ and let $q_i = m - (m + \mathrm{LGD})\,\hat p_i$ be the profit expected by the model. The change in profit per applicant is estimated by

$$
\hat\theta_{\mathrm{D}} = \frac{1}{n}\sum_i \Delta_i q_i, \qquad
\hat\theta_{\mathrm{IPS}} = \frac{1}{n}\sum_i \Delta_i \frac{a_i}{e_i} r_i, \qquad
\hat\theta_{\mathrm{DR}} = \frac{1}{n}\sum_i \Delta_i \left\{ q_i + \frac{a_i}{e_i}(r_i - q_i) \right\}.
$$

Inverse propensity scoring (Horvitz and Thompson, 1952) is unbiased when $e_i$ is the probability that was used and is positive wherever $\Delta_i \ne 0$. The self-normalized version (Swaminathan and Joachims, 2015) divides by the sum of the weights among the applicants with $\Delta_i \ne 0$ and multiplies by their number, which is known here, so it has a small-sample bias in exchange for insensitivity to the realized share of approvals. The doubly robust estimate (Dudík et al., 2011) is unbiased if either the PDs or the approval probabilities are right. Working with $\Delta_i$ removes applicants who are treated alike by both rules, whose outcomes would otherwise add variance without information about the change.

Standard errors are those of the mean of the summands, with the linearized summand for the self-normalized ratio. The interval of $\hat\theta_{\mathrm{D}}$ reflects sampling of applicants and not error of the PDs, which is why it can be narrow and wrong.

**Design of the random approvals.** If a share $\varepsilon$ of the applicants in $[t_0, t_1)$ is approved at random, the variance of the estimate is approximately $s\,\sigma^2 / (n\varepsilon)$, where $s$ is the share of applicants in the interval and $\sigma^2$ the mean squared profit of a loan there. Halving the standard error takes four times the approvals. The expected cost is $-\varepsilon\,\theta$ per applicant, with $\theta$ the true change, so it is at most the share $\varepsilon$ of the loss that a wrong move of the cut-off would cause. Random approvals above $t_1$ cost more and do not enter the estimate.

**Assumptions.** Approval probabilities must be recorded at decision time and not reconstructed. Applicants are independent, outcomes do not depend on the number of approvals, and all applicants accept the offer; with partial take-up the outcome is observed for booked loans only and $e_i$ must include the probability of booking. The PD model must be fitted on data from before the log, as here, or cross-fitted. Results hold for the applicant mix of the log, and two years must pass before its outcomes are complete.
### 16.11 Calibration within intersecting segments

Let $\mathcal S$ be a family of overlapping segments, here the bands of age, utilization, delinquency count, income, debt ratio and dependents and all their pairwise intersections. PDs are calibrated on $S$ if $\mathbb E[y - \hat p \mid S] = 0$. With

$$
z_S = \frac{\sum_{i \in S} (y_i - \hat p_i)}{\sqrt{\sum_{i \in S} \hat p_i (1 - \hat p_i)}},
$$

the audit flags $S$ when $|z_S| > c$, where $c$ is the upper 5% point of $\max_S |z_S|$ when the outcomes are independent draws with probabilities $\hat p_i$. The point is found by simulating 500 outcome vectors (the idea of Westfall and Young, 1993). Overlapping segments have correlated statistics, so this limit is lower than that of Bonferroni and keeps the probability of any false flag at 5%.

**Correction.** Multicalibration asks for calibration on $S$ at every level of the PD (Hébert-Johnson et al., 2018). Cells are the segments crossed with four bands of the current PD. The procedure takes the cell with the largest $|z|$, adds the shift $\operatorname{logit} \bar y - \operatorname{logit} \bar p$ to the log-odds of its members, recomputes the bands, and repeats until no $|z|$ exceeds the simulated limit for cells. For a new applicant the same shifts are applied in the same order. The published algorithm stops at a fixed tolerance on the gap; a statistical limit is used here so that the correction does not chase noise in small cells.

**Reading.** Corrections move applicants with equal scores apart, so discrimination and decisions change, unlike under Platt scaling. A flagged pair usually means a missing interaction, and adding it to the model is preferable because the term can be explained and monitored. Reason codes are computed from the model and not from the corrections, so corrected PDs must not be used for declines unless the corrections enter the attribution. Segments contain age, which Regulation B permits in an empirically derived, demonstrably and statistically sound system only if the age of an elderly applicant is not given a negative factor or value. Cells with fewer than 100 applicants are not audited.

## References

- Aalen, O. O., and Johansen, S. (1978). An empirical transition matrix for non-homogeneous Markov chains based on censored observations. *Scandinavian Journal of Statistics*, 5(3), 141-150.
- Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2623-2631.
- Allison, P. D. (1982). Discrete-time methods for the analysis of event histories. *Sociological Methodology*, 13, 61-98.
- Altman, E. I., Brady, B., Resti, A., and Sironi, A. (2005). The link between default and recovery rates: Theory, empirical evidence, and implications. *Journal of Business*, 78(6), 2203-2228.
- Artzner, P., Delbaen, F., Eber, J.-M., and Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*, 9(3), 203-228.
- Banasik, J., Crook, J. N., and Thomas, L. C. (1999). Not if but when will borrowers default. *Journal of the Operational Research Society*, 50(12), 1185-1190.
- Basel Committee on Banking Supervision (2005). *Studies on the Validation of Internal Rating Systems*. Working Paper No. 14, Bank for International Settlements.
- Basel Committee on Banking Supervision (2006). *International Convergence of Capital Measurement and Capital Standards: A Revised Framework*. Bank for International Settlements.
- Bellotti, T., and Crook, J. (2009). Credit scoring with macroeconomic variables using survival analysis. *Journal of the Operational Research Society*, 60(12), 1699-1707.
- Bergmeir, C., and Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192-213.
- Bialek, J., Kuberski, W., Perrakis, N., and Bifet, A. (2024). Estimating model performance under covariate shift without labels. *arXiv:2401.08348*.
- Board of Governors of the Federal Reserve System (2011). *Supervisory Guidance on Model Risk Management*, SR Letter 11-7.
- Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24(1), 49-64.
- Breiman, L. (2001). Statistical modeling: The two cultures. *Statistical Science*, 16(3), 199-231.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1-3.
- Brown, L. D., Cai, T. T., and DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statistical Science*, 16(2), 101-133.
- Cawley, G. C., and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079-2107.
- Chen, J., Kallus, N., Mao, X., Svacha, G., and Udell, M. (2019). Fairness under unawareness: Assessing disparity when protected class is unobserved. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 339-348.
- Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37-46.
- Consumer Financial Protection Bureau (2014). *Using Publicly Available Information to Proxy for Unidentified Race and Ethnicity: A Methodology and Assessment*.
- Cox, D. R. (1958). Two further applications of a model for binary regression. *Biometrika*, 45(3/4), 562-565.
- Crook, J., and Banasik, J. (2004). Does reject inference really improve the performance of application scoring models? *Journal of Banking and Finance*, 28(4), 857-874.
- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., and Harshman, R. (1990). Indexing by latent semantic analysis. *Journal of the American Society for Information Science*, 41(6), 391-407.
- DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics*, 44(3), 837-845.
- Dudík, M., Langford, J., and Li, L. (2011). Doubly robust policy evaluation and learning. *Proceedings of the 28th International Conference on Machine Learning*, 1097-1104.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
- Eilers, P. H. C., and Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science*, 11(2), 89-121.
- Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973-978.
- Elliott, M. N., Morrison, P. A., Fremont, A., McCaffrey, D. F., Pantoja, P., and Lurie, N. (2009). Using the Census Bureau's surname list to improve estimates of race/ethnicity and associated disparities. *Health Services and Outcomes Research Methodology*, 9(2), 69-83.
- European Banking Authority (2017). *Guidelines on PD Estimation, LGD Estimation and the Treatment of Defaulted Exposures*. EBA/GL/2017/16.
- Figueroa, R. L., Zeng-Treitler, Q., Kandula, S., and Ngo, L. H. (2012). Predicting sample size required for classification performance. *BMC Medical Informatics and Decision Making*, 12, 8.
- Fine, J. P., and Gray, R. J. (1999). A proportional hazards model for the subdistribution of a competing risk. *Journal of the American Statistical Association*, 94(446), 496-509.
- Frénay, B., and Verleysen, M. (2014). Classification in the presence of label noise: A survey. *IEEE Transactions on Neural Networks and Learning Systems*, 25(5), 845-869.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232.
- Friedman, J. H., and Popescu, B. E. (2008). Predictive learning via rule ensembles. *The Annals of Applied Statistics*, 2(3), 916-954.
- Frye, J. (2000). Depressing recoveries. *Risk*, 13(11), 108-111.
- Frye, J., and Jacobs, M. (2012). Credit loss and systematic loss given default. *Journal of Credit Risk*, 8(1).
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44.
- Goldstein, A., Kapelner, A., Bleich, J., and Pitkin, E. (2015). Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation. *Journal of Computational and Graphical Statistics*, 24(1), 44-65.
- Gordy, M. B. (2003). A risk-factor model foundation for ratings-based bank capital rules. *Journal of Financial Intermediation*, 12(3), 199-232.
- Gorishniy, Y., Rubachev, I., and Babenko, A. (2022). On embeddings for numerical features in tabular deep learning. *Advances in Neural Information Processing Systems*, 35.
- Grinsztajn, L., Oyallon, E., and Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems*, 35.
- Hand, D. J. (2009). Measuring classifier performance: A coherent alternative to the area under the ROC curve. *Machine Learning*, 77(1), 103-123.
- Hand, D. J., and Anagnostopoulos, C. (2014). A better Beta for the H measure of classification performance. *Pattern Recognition Letters*, 40, 41-46.
- Hand, D. J., and Henley, W. E. (1993). Can reject inference ever work? *IMA Journal of Mathematics Applied in Business and Industry*, 5(1), 45-55.
- Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems*, 29.
- Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., and Rosati, R. A. (1982). Evaluating the yield of medical tests. *JAMA*, 247(18), 2543-2546.
- Hastie, T., and Tibshirani, R. (1990). *Generalized Additive Models*. Chapman and Hall.
- Hébert-Johnson, Ú., Kim, M. P., Reingold, O., and Rothblum, G. N. (2018). Multicalibration: Calibration for the (computationally-identifiable) masses. *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80, 1939-1948.
- Horvitz, D. G., and Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663-685.
- Hosmer, D. W., and Lemeshow, S. (1980). Goodness of fit tests for the multiple logistic regression model. *Communications in Statistics: Theory and Methods*, 9(10), 1043-1069.
- International Accounting Standards Board (2014). *IFRS 9 Financial Instruments*. IFRS Foundation.
- Kallus, N., Mao, X., and Zhou, A. (2022). Assessing algorithmic fairness with unobserved protected class using data combination. *Management Science*, 68(3), 1959-1981.
- Kamiran, F., and Calders, T. (2012). Data preprocessing techniques for classification without discrimination. *Knowledge and Information Systems*, 33(1), 1-33.
- Kaplan, E. L., and Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457-481.
- Karlan, D., and Zinman, J. (2009). Observing unobservables: Identifying information asymmetries with a consumer credit field experiment. *Econometrica*, 77(6), 1993-2008.
- Kaufman, S., Rosset, S., Perlich, C., and Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 15.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30.
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Kull, M., Silva Filho, T., and Flach, P. (2017). Beta calibration: A well-founded and easily implemented improvement on logistic calibration for binary classifiers. *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR 54, 623-631.
- Kutner, M. H., Nachtsheim, C. J., Neter, J., and Li, W. (2005). *Applied Linear Statistical Models* (5th ed.). McGraw-Hill/Irwin.
- Lopez-Paz, D., and Oquab, M. (2017). Revisiting classifier two-sample tests. *International Conference on Learning Representations*.
- Loshchilov, I., and Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations*.
- Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., and Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67.
- Marx, C. T., Calmon, F. P., and Ustun, B. (2020). Predictive multiplicity in classification. *Proceedings of the 37th International Conference on Machine Learning*, PMLR 119.
- Meinshausen, N., and Bühlmann, P. (2010). Stability selection. *Journal of the Royal Statistical Society: Series B*, 72(4), 417-473.
- Nadeau, C., and Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239-281.
- Natarajan, N., Dhillon, I. S., Ravikumar, P., and Tewari, A. (2013). Learning with noisy labels. *Advances in Neural Information Processing Systems*, 26.
- Niculescu-Mizil, A., and Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning*, 625-632.
- Nogueira, S., Sechidis, K., and Brown, G. (2018). On the stability of feature selection algorithms. *Journal of Machine Learning Research*, 18(174), 1-54.
- Northcutt, C. G., Jiang, L., and Chuang, I. L. (2021). Confident learning: Estimating uncertainty in dataset labels. *Journal of Artificial Intelligence Research*, 70, 1373-1411.
- Papke, L. E., and Wooldridge, J. M. (1996). Econometric methods for fractional response variables with an application to 401(k) plan participation rates. *Journal of Applied Econometrics*, 11(6), 619-632.
- Paul, P., Pennell, M. L., and Lemeshow, S. (2013). Standardizing the power of the Hosmer-Lemeshow goodness of fit test in large data sets. *Statistics in Medicine*, 32(1), 67-80.
- Perlich, C., Provost, F., and Simonoff, J. S. (2003). Tree induction vs. logistic regression: A learning-curve analysis. *Journal of Machine Learning Research*, 4, 211-255.
- Phillips, R. L. (2018). *Pricing Credit Products*. Stanford University Press.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61-74.
- Pluto, K., and Tasche, D. (2006). Estimating probabilities of default for low default portfolios. In B. Engelmann and R. Rauhmeier (Eds.), *The Basel II Risk Parameters*. Springer.
- Prentice, R. L., Kalbfleisch, J. D., Peterson, A. V., Flournoy, N., Farewell, V. T., and Breslow, N. E. (1978). The analysis of failure times in the presence of competing risks. *Biometrics*, 34(4), 541-554.
- Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of EMNLP-IJCNLP*, 3982-3992.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581-592.
- Saerens, M., Latinne, P., and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21-41.
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function. *Journal of Statistical Planning and Inference*, 90(2), 227-244.
- Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn and A. W. Tucker (Eds.), *Contributions to the Theory of Games II* (pp. 307-317). Princeton University Press.
- Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.
- Stepanova, M., and Thomas, L. (2002). Survival analysis methods for personal loan data. *Operations Research*, 50(2), 277-289.
- Stiglitz, J. E., and Weiss, A. (1981). Credit rationing in markets with imperfect information. *American Economic Review*, 71(3), 393-410.
- Sun, X., and Xu, W. (2014). Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 1389-1393.
- Swaminathan, A., and Joachims, T. (2015). The self-normalized estimator for counterfactual learning. *Advances in Neural Information Processing Systems*, 28.
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting*, 16(4), 437-450.
- Thomas, L. C., Edelman, D. B., and Crook, J. N. (2002). *Credit Scoring and Its Applications*. SIAM.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267-288.
- Tsiatis, A. (1975). A nonidentifiability aspect of the problem of competing risks. *Proceedings of the National Academy of Sciences*, 72(1), 20-22.
- Ustun, B., Spangher, A., and Liu, Y. (2019). Actionable recourse in linear classification. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 10-19.
- Varma, S., and Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.
- van Buuren, S., and Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software*, 45(3), 1-67.
- Vasicek, O. A. (2002). The distribution of loan portfolio value. *Risk*, 15(12), 160-162.
- Verbraken, T., Bravo, C., Weber, R., and Baesens, B. (2014). Development and application of consumer credit scoring models using profit-based classification measures. *European Journal of Operational Research*, 238(2), 505-513.
- Vovk, V., and Petej, I. (2014). Venn-Abers predictors. *Proceedings of the 30th Conference on Uncertainty in Artificial Intelligence*.
- Vovk, V., Gammerman, A., and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Vovk, V., Petej, I., and Fedorova, V. (2015). Large-scale probabilistic predictors with and without guarantees of validity. *Advances in Neural Information Processing Systems*, 28.
- Wachter, S., Mittelstadt, B., and Russell, C. (2018). Counterfactual explanations without opening the black box: Automated decisions and the GDPR. *Harvard Journal of Law and Technology*, 31(2), 841-887.
- Westfall, P. H., and Young, S. S. (1993). *Resampling-Based Multiple Testing: Examples and Methods for p-Value Adjustment*. Wiley.
- Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259.
- Wood, S. N. (2017). *Generalized Additive Models: An Introduction with R* (2nd ed.). Chapman and Hall/CRC.
- Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694-699.
- Zadrozny, B., Langford, J., and Abe, N. (2003). Cost-sensitive learning by cost-proportionate example weighting. *Proceedings of the 3rd IEEE International Conference on Data Mining*, 435-442.
