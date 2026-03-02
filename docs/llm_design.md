# LLM Layer Design

This document describes the design of `credit_risk.llm`: what the language model is allowed to do, how its inputs and outputs are controlled, and how its behaviour is measured. The statistical model is documented in [methodology.md](methodology.md).

## 1. Scope

The credit decision is made by the PD model and the cut-off. The LLM layer writes text around a decision that has already been made, for two readers:

- **Applicants** receive an adverse action notice that states the principal reasons for a decline in plain language.
- **Credit analysts** receive a short case summary that relates the model output to the relevant sections of the credit policy.
- **The intake process** receives structured fields read from a free-text application, for channels where applicants describe their situation in their own words.

The LLM never sees a decision it can change, never computes a number that is used downstream, and never sends text to a customer that has not passed deterministic validation. Extraction is the one place where the model's output becomes a model input, and there it may only copy a number the applicant wrote: every value must come with a verbatim quote that contains it. These constraints follow from treating the LLM as a component of a model in the sense of supervisory model risk guidance (Board of Governors of the Federal Reserve System, 2011): its output must be verifiable, its failure modes documented and its performance monitored.

## 2. Architecture

```mermaid
flowchart TB
    subgraph Model["PD model (deterministic)"]
        X[Applicant attributes] --> P[PD and decision]
        X --> S[SHAP attributions]
        S --> R[Reason codes, up to four]
    end

    subgraph Notice["Adverse action notice"]
        R --> NP[Prompt adverse_action v1]
        P --> NP
        NP --> C1[LLM client]
        C1 --> V1{JSON schema, code grounding, prohibited bases}
        V1 -->|pass| N1[Notice]
        V1 -->|fail after retry| T1[Template notice]
    end

    subgraph Summary["Analyst summary"]
        R --> Q[Retrieval queries]
        P --> Q
        Q --> RET[Policy retriever: TF-IDF, BM25, dense or hybrid]
        POL[(Credit policy sections)] --> RET
        RET --> SP[Prompt underwriter_summary v1]
        R --> SP
        P --> SP
        SP --> C2[LLM client]
        C2 --> V2{JSON schema, citations within retrieved set}
        V2 -->|pass| N2[Summary]
        V2 -->|fail| MR[Flag for manual review]
    end

    U[Applicant free text] --> G{Injection screen}
    G -->|flagged| MR
    G -->|clean| SP

    subgraph Intake["Application intake"]
        G -->|clean| EP[Prompt application_extraction v1]
        EP --> C3[LLM client]
        C3 --> V3{Types, bounds, verbatim quote containing the value}
        V3 --> CC{Comparison with bureau record}
        B[(Bureau attributes)] --> CC
        CC -->|consistent| X
        CC -->|material difference| MR
    end

    subgraph Monitoring["Monitoring commentary"]
        D[(Drift and performance tables)] --> MP[Prompt monitoring_commentary v1]
        MP --> C4[LLM client]
        C4 --> V4{Cited cells exist, every number equals a cited cell, alerts covered}
        D --> T4[Template commentary]
        V4 -->|pass| M1[Commentary]
        V4 -->|fail after retry| T4
    end
```

Every arrow into the LLM client carries only content the system produced or screened. Raw attribute values are not placed in the notice prompt; the model sees reason codes and their fixed descriptions.

## 3. Components

### 3.1 Client

`llm.client` defines one interface, `complete(system, user, temperature, json_mode)`, with three implementations:

| Implementation | Use |
| --- | --- |
| `MockLLM` | Deterministic responses from a function of the prompt. Used in every test, so CI needs no network or key. |
| `OpenAICompatibleLLM` | Any endpoint that implements the OpenAI chat completions API, including self-hosted servers. |
| `RetryingClient` | Wraps either of the above with exponential backoff ($\Delta t_k = \Delta t_0 \cdot 2^k$, up to three retries) and logs tokens, latency and estimated cost per call. |
| `CachingClient` | Serves repeated temperature-zero calls from a response cache (Section 3.1.1). |
| `BudgetedClient` | Enforces a cost and call budget per task, counts latency breaches, and can hold its own cache. |

The provider is chosen by `LLM_PROVIDER` (default `mock`); `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY` configure a real endpoint. Keys are read from the environment only and are never written to logs or artifacts. Generation uses temperature zero so that repeated runs on the same input are as close to deterministic as the provider allows.

#### 3.1.1 Response cache and task budgets

`llm.cache` stores responses in SQLite, in memory or in a file, under the key

$$
\kappa = \mathrm{SHA256}\big(\text{model},\ \text{system prompt},\ \text{user prompt},\ \text{temperature},\ \text{max tokens},\ \text{JSON mode}\big),
$$

computed on the rendered prompts. The key is a fingerprint of everything that determines the request, so a new prompt version, a changed input or a different model always misses the cache and no stale answer can be served after a change; the template fingerprint logged with every output (Section 3.2) identifies which version produced a cached entry. Only temperature-zero calls are cached, entries can expire after a fixed age, and a cached response is marked as such and costs nothing in the usage log. The cache pays off where identical requests recur: re-running an evaluation set after a change elsewhere, regenerating notices for a batch after a partial failure, and the many declines that share the same reason codes, whose notice prompts contain only codes and are therefore identical.

A budget per task, read from `configs/llm_budgets.yaml`, caps billed cost and billed calls for one run and sets a latency target per call. Before each billed call the client checks that the calls so far plus the most expensive call so far stay within the caps, and raises `BudgetExceeded` otherwise; cache hits are served before the check. The retry wrapper does not retry this error. Notice generation catches it and returns the template notice, so a spent budget changes the wording an applicant receives, never whether a notice is sent. Latency is not enforced by cancelling requests; calls above the target are counted, and the report gives billed calls, cache hit rate, cost, median and 95th percentile latency and whether the run stayed within budget. `credit-risk llm-budget` runs the notice case set twice through a cached, budgeted client; with the offline baseline the second pass is served entirely from the cache, which gives a hit rate of 0.5 and halves the billed calls.

### 3.2 Prompts

Prompts are YAML files in `llm/prompts/` named `<name>_v<version>.yaml`, each with a system message, a user template with `$variable` placeholders and a description. Rendering fails if a variable is missing. The SHA-256 fingerprint of the template text (first twelve hex characters) is stored with every generation, so any output can be traced to the exact prompt that produced it. A prompt change is a new file and a new version, never an edit in place.

Each file has a status, `production` or `candidate`. Callers get the latest production version unless they ask for another, so adding a file does not change what runs. A candidate is promoted by changing its status after the comparison report of Section 4 shows it is no worse on the evaluation set. Two candidates exist: `adverse_action` v2, which limits each reason statement to one sentence of at most 25 words without numbers or technical terms, and `application_extraction` v2, which adds rules for distracting numbers, count words, delinquency paraphrases and units, and one worked example.

Two checks keep this rule from depending on discipline. The lock file `llm/prompts/prompts.lock.json` records the fingerprint of every version. `credit-risk prompt-regression` compares it with the files and reports a version whose template changed (with the next free version number to use instead), a version not yet locked, a new version identical to an earlier one, and a locked version whose file is gone. `--update-lock` adds new versions but refuses to rewrite a locked entry, so a released version cannot change. The status field is outside the fingerprint, so promoting a candidate does not count as a change. Second, `llm/prompts/snapshots` stores, for every version, the system and user messages rendered from fixed inputs and the reply of the offline responder for that task (the echo notice writer, the rule-based extractor, the lexical judge and the extractive policy answerer; a hash-tagged mock reply elsewhere). The inputs are formatted by the helpers the tasks use, such as `render_tables` and `field_list`, so a change in formatting code that leaves every template untouched still changes the snapshot. Differences are printed as unified diffs and fail the check until the snapshots are rewritten with `--update-snapshots`, which makes the change visible in review. A test runs both checks against the repository. The snapshots describe the offline pipeline only; how a change affects a real model is measured with the comparison report of Section 4.

### 3.3 Adverse action notices

Regulation B requires a creditor that takes adverse action to provide a statement of the specific principal reasons (12 CFR 1002.9). The reasons come from the attribution-based reason codes described in the methodology; the LLM only rewrites them for a general reader.

A draft is accepted when all of the following hold:

1. The reply parses as a JSON object with the keys `summary`, `reasons` and `next_steps`.
2. Every item in `reasons` has a `code` and a `statement`, and the sequence of codes equals the model's reason codes in the same order. A code that the model did not produce is recorded as a hallucination.
3. No statement mentions a prohibited basis under the Equal Credit Opportunity Act (age, race, sex, marital status, religion, national origin, receipt of public assistance) or a term that would reveal one. A second list covers common proxies: life-stage terms for age (retirement, pension, years of age), family terms for marital status (spouse, divorce), benefit terms for public assistance, origin and faith terms, and location terms (zip code, neighborhood) that can stand in for race. "Single" is not flagged when it counts something, as in "a single late payment".
4. There are at most four reasons, and each statement names the topic of its own code (for example "late", "past due" or "missed" for `DELINQ`), so a valid code cannot carry an invented reason and two statements cannot be swapped.

A failed draft is regenerated once. If the second draft also fails, a deterministic template built from the reason code descriptions is used and the fallback is recorded. An applicant therefore always receives a compliant notice, and the LLM can improve its wording but cannot introduce content.

### 3.4 Policy retrieval

The credit policy in `llm/policy/` is written for this project and is illustrative. It is split into one chunk per second-level section whose heading carries an identifier such as `POL-3`. Two retrievers share one interface:

- `TfidfRetriever` ranks chunks by cosine similarity of character 3- to 5-gram TF-IDF vectors with sublinear term frequency. Character n-grams make the match robust to inflection ("utilization", "utilized") without a stemmer.
- `BM25Retriever` ranks chunks by Okapi BM25 on lower-cased, lightly stemmed words without stopwords (Robertson and Zaragoza, 2009). For query terms $t$, chunk $d$ of length $|d|$ and mean length $\overline{|d|}$,
  $$\mathrm{BM25}(q, d) = \sum_{t \in q} \log\Big(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\Big) \frac{f_{t,d}\,(k_1 + 1)}{f_{t,d} + k_1 (1 - b + b\,|d| / \overline{|d|})},$$
  with $N$ chunks, $n_t$ of them containing $t$, $k_1 = 1.2$ and $b = 0.75$.
- `LsaRetriever` projects word TF-IDF vectors on the eight leading singular vectors of the chunk-term matrix (latent semantic analysis; Deerwester et al., 1990) and ranks by cosine similarity, so a query can match through co-occurring terms it does not contain. It is the offline dense retriever.
- `EmbeddingRetriever` ranks chunks by cosine similarity of normalized Sentence-BERT embeddings (Reimers and Gurevych, 2019) and replaces LSA as the dense retriever when the `embed` extra is installed.
- `HybridRetriever` fuses the full rankings of several retrievers by reciprocal rank fusion (Cormack et al., 2009): chunk $d$ scores $\sum_m w_m / (c + r_m(d))$, where $r_m(d)$ is its rank under retriever $m$ and $c = 60$. Ranks are fused rather than scores because a BM25 score and a cosine similarity are on different scales, and a learned combination would need more labeled queries than exist.

For a case, one query is built from the decision and all reason descriptions, and one query from each reason description alone. The union of the top two hits per query, in order of first appearance, is passed to the prompt. This favours coverage of every reason over the precision of a single query.

### 3.5 Analyst summary

The summary follows the retrieval-augmented generation pattern (Lewis et al., 2020). The prompt contains the PD, the decision, the reason codes and the retrieved policy excerpts with their identifiers, and asks for a JSON object with a summary, a list of cited excerpt identifiers and a recommendation in {approve, decline, refer}. The output is rejected if any identifier cited in the list or in the summary text in square brackets was not among the excerpts shown to the model, or if the recommendation is outside the allowed set. A rejected summary is not repaired; the case is flagged so that an analyst reads the model output directly.

### 3.6 Policy question answering

`llm.policy_qa` answers free-form questions from credit staff, such as "when must a 90-day delinquency be reviewed?", from the top $k = 3$ sections returned by the retriever. Prompt `policy_qa` v1 asks for a JSON object with an `answerable` flag and the answer split into atomic claims, each with the identifiers of the sections it rests on, and tells the model to decline when the sections do not cover the question. Splitting the answer into claims is what makes it checkable: the summary of Section 3.5 verifies only identifiers, whereas here every claim is compared with the text of the sections it cites, following the atomic fact evaluation of Min et al. (2023).

A claim $c$ citing the section set $S_c$ is labeled as follows. If $S_c$ is empty it has no citation; if $S_c$ contains a section that was not retrieved, the citation is invalid. Otherwise, with $W(\cdot)$ the set of stemmed content words and $N(\cdot)$ the set of non-zero numbers after unit handling (the same parser as in Section 3.8), the claim is supported when

$$
N(c) \subseteq N(S_c) \quad \text{and} \quad \frac{\lvert W(c) \cap W(S_c)\rvert}{\lvert W(c)\rvert} \ge 0.6,
$$

and unsupported otherwise. The numeric condition catches the failure that matters most in a policy answer, a changed threshold or count, and the coverage condition catches claims about a topic the cited section does not discuss. Neither detects a negated or reversed rule that reuses the section's words ("two late payments do not lead to a decline"), so an optional judge, a second model call with prompt `claim_judge` that sees only the claim and its cited sections, can veto a lexically supported claim. The judge is itself a model and can err in both directions; it is a second filter, not ground truth. The faithfulness of an answer is the share of its claims that are supported.

**Retrieval or full context.** With a policy this short, the whole document fits in a prompt, so retrieval must earn its place. `context_study` in `llm.policy_qa` runs the evaluation once per retriever and $k$ and once with `FullContext`, which returns every section in document order, and reports context recall (the share of relevant sections shown, an upper bound on accuracy for any reader), answer accuracy, claim faithfulness, citation precision and mean prompt tokens from the usage log. With BM25 and the extractive reader, $k = 2$ already shows every relevant section for the 12 covered questions, and the full policy costs 913 prompt tokens against 374 at $k = 3$. Its advantage is on paraphrased questions, where context recall at $k = 3$ is 0.57 against 1.00. Whether a model turns that into accuracy, or loses accuracy to the longer input (Liu et al., 2024), is a property of the model and is measured with a provider.

**Cut-off for showing claims.** The coverage threshold of 0.6 is a convention and says nothing about how many unsupported claims pass it. `llm/claim_filter.py` replaces it by a cut-off with a stated bound. Each claim has a score $s$, its word coverage, set to zero when a number is missing from the cited text or a citation is absent or invalid. Claims with $s > \lambda$ are shown. For answer $i$ with $k_i$ claims let

$$L_i(\lambda) = \frac{1}{k_i}\,\#\{\text{unsupported claims of answer } i \text{ with } s > \lambda\},$$

which cannot rise with $\lambda$. Given $n$ answers whose claims a reviewer has labeled, conformal risk control (Angelopoulos, Bates, Fisch et al., 2024) takes

$$\hat\lambda = \inf\left\{\lambda : \frac{1}{n + 1}\left(\sum_{i=1}^{n} L_i(\lambda) + 1\right) \le \alpha\right\}$$

and guarantees $\mathbb E[L_{n+1}(\hat\lambda)] \le \alpha$ for a new answer exchangeable with the labeled ones, in finite samples and whatever the quality of the score. If $n < 1/\alpha - 1$ no claim is shown. The expectation runs over the labeled sample as well as the new answer, so a given sample can lead to a cut-off whose risk is somewhat above $\alpha$. The bound is on the share of all claims in the answer; the share among the claims shown is larger and is reported but not controlled, because it can rise when supported claims are removed. Mohri and Hashimoto (2024) bound the probability of any unsupported claim instead, which suits short answers where one error matters as much as several.

`credit-risk claim-filter --labels file.csv` computes $\hat\lambda$ from reviewed claims, and `credit-risk policy-qa --question "..." --claim-cutoff 0.7` applies a cut-off and rebuilds the answer from the remaining claims. The guarantee ends when answers change: after a change of model, prompt or policy the labeled sample must be drawn again.
### 3.7 Guardrails for applicant text

Any free text supplied by an applicant is untrusted input that may be placed in a prompt, which makes the system exposed to direct and indirect prompt injection (Perez and Ribeiro, 2022; Greshake et al., 2023). Before use, text is normalized to Unicode NFKC, stripped of control characters, whitespace-collapsed and truncated to 500 characters. It is then screened with patterns for five attack families: instruction override, role change, prompt extraction, attempts to steer the decision, and chat-template delimiters (Markdown fences, role tags, `[INST]`, `<|im_start|>`, `### SYSTEM:` headers and `[[system]]` blocks). The patterns are matched on the sanitized text and on a de-obfuscated view of it, in which Cyrillic and Greek letters that look like Latin ones are mapped to Latin (NFKC normalization keeps them distinct), digits inside words that also contain letters are read as letters ("1gn0re"), letters separated by single spaces are joined, and base64 tokens of at least 16 characters that decode to printable ASCII are appended in decoded form. The view is used for screening only; the model receives the sanitized text. Flagged text is not sent to the model and the case goes to manual review.

Pattern screening is a first line of defence with known limits. It catches common phrasings and is easy to audit, but an adaptive attacker can paraphrase around it. The structural controls carry more weight: the LLM has no tools that write (the assistant of Section 3.14 can only read), no access to the decision, and every output is validated against data the system already holds.

### 3.8 Field extraction from application text

`llm.extraction` reads eleven fields from a free-text application: age, monthly income, monthly debt payments, dependents, open credit lines, real estate loans, revolving utilization, the three delinquency counts, and the loan purpose as one of the categories in `data/synthetic_text.py`. Each field has a type (whole number, monthly amount, percentage returned as a fraction, or category) and bounds. Prompt `application_extraction` v1 asks for a JSON object with a value and an exact supporting quote per field, null for both when the field is not stated, and tells the model that the application text is data rather than instructions.

A field is accepted only if (i) the value has the declared type and lies within bounds, (ii) the quote, after whitespace and case normalization, is a substring of the screened application text, and (iii) for numeric fields, the quote contains a number equal to the value after unit handling: thousands written as `k`, currency symbols and separators, percentages, and number words from zero to twelve including "once", "twice" and "never". A field that fails any check is set to null and listed with the reason; the application is then routed to review. Field failures are not retried, because a second sample from the same prompt would hide rather than resolve the disagreement. Only a reply that is not valid JSON with a `fields` object is retried once. The application text passes the injection screen of Section 3.7 first, with a 2,000 character limit, and flagged text is never sent. Personal data is then redacted (Section 3.12).

Accepted fields map to the benchmark attributes, with the debt ratio computed as monthly debt payments over monthly income. The model never computes the ratio itself.

`llm.extraction_baseline` implements a rule-based extractor that classifies clauses by keywords and returns the same JSON structure. It is the reference point for the LLM in the evaluation and serves as the deterministic mock in tests.

**Few-shot examples.** `extract_fields(..., examples=...)` appends a block of worked examples to the system message; the prompt fingerprint stays that of the template, since the examples are data chosen per application. `llm.demonstrations` builds the block from a labeled pool of applications whose generator records the quote for every stated field, and selects $m$ examples by one of three rules: none, uniformly at random, or the $m$ nearest to the application by cosine similarity of word unigram and bigram TF-IDF vectors, with the most similar placed last (Liu et al., 2022). Offline, a pattern-learning responder applies the rule-based extractor and fills fields it missed with patterns induced from the examples (the example quote with its number replaced by a number slot). On 300 synthetic applications, field accuracy rises from 0.780 with no examples to 0.941 with eight random and 0.984 with eight nearest examples, and nearest-neighbour selection matches the accuracy of twice as many random examples at about half the added prompt tokens. Because the responder learns only exact phrasings, the study measures the value of choosing examples that cover the application's phrasings, not the in-context learning ability of a model.

### 3.9 Consistency with the bureau record

An accepted extraction shows that the applicant wrote a value, not that it is true. `llm.consistency` compares each extracted field with the same attribute on the bureau record: age, monthly income, monthly debt payments (the bureau debt ratio times the income on file), revolving utilization, the three delinquency counts, open credit lines, real estate loans and dependents. A difference within tolerance is consistent: one year for age, 10% of the bureau value for income, 20% for debt payments, ten percentage points for utilization, and none for counts. A larger difference is classified by direction. It is material when it lowers the applicant's apparent risk (income above, debt payments, utilization or delinquencies below the bureau value, or any difference in age) and informational otherwise. Each material finding carries a code such as `INCOME_OVERSTATED`, and any material finding sends the application to review.

The bureau is the system of record. The reconciled model inputs take the bureau value when one exists and the stated value only to fill a gap, so a misstatement or an extraction error cannot change the PD of an applicant with a complete bureau file. The same comparison catches the residual risk of Section 3.8, a correct number attached to the wrong field, when the field it lands in is on file.

### 3.10 Monitoring commentary

Monitoring reports are read for their commentary, and a commentary that misstates a PSI or an AUC is worse than none. `llm.commentary` gives the model the drift table (PSI, reference and current mean per input and for the score), a summary table with the number of inputs above each PSI threshold, and a performance table (mean PD, default rate and ROC-AUC for the reference and current samples, NaN where outcomes are not yet known). Every numeric cell is shown with an identifier `<table>.<row>.<column>`, and the reply must be a list of sentences, each with the identifiers of the cells it uses.

A draft is published only if three checks pass. Every cited identifier exists. Every number written in a sentence equals one of the cells that sentence cites, up to the rounding implied by the digits written: a number written with $d$ decimals, $\hat v$, matches a cell $v$ when $|\hat v - v| \le \frac{1}{2} 10^{-d}$, and a percentage matches when $|\hat v - 100v| \le \frac{1}{2}10^{-d}$. Digits inside identifiers such as `late_30_59` are not read as numbers. Finally, every input with a PSI of 0.25 or more is named. The prompt forbids derived numbers, and the check enforces it: a difference or a ratio does not equal any cited cell and is rejected, as is a correct number attributed to the wrong cell. After a failed retry the template commentary is used. It is built from the same cells and checked by the same function, so a defect in the template raises an error instead of reaching a report. The check verifies numbers and coverage, not the qualitative wording; a sentence that calls a significant shift minor would pass, which is why the template and the prompt restrict commentary to stating values and leave interpretation to the reviewer.

### 3.11 Structured outputs and repair

Every task that asks for JSON declares a schema in `llm.structured.TASK_SCHEMAS`: required keys, no additional keys, types, enumerations such as the judge verdict and the pairwise preference, and length limits such as at most four notice reasons. The validator covers the subset of JSON Schema these schemas use (`type`, `properties`, `required`, `additionalProperties`, `items`, `enum`, `minimum`, `maximum`, `minLength`, `minItems`, `maxItems`) and reports each violation with its path, for example `$.reasons[0].statement`, and a kind: parse, type, required, additional, enum, range or length. Enumerations compare types as well as values, so `true` does not pass as the preference `1`.

`complete_structured` handles a reply in three steps. It parses the reply after removing a Markdown fence; if that fails it takes the outermost `{...}` span, which recovers a valid object wrapped in prose without another call; it then validates the object. A reply that still fails is sent back under the task's own system message with the original request, the earlier reply (indented, so that it cannot be read as a new input line) and the list of violations, using the versioned `json_repair` prompt. With $K$ repair rounds a request costs at most $K + 1$ calls. Only the shape of the output is repaired. Grounding, prohibited-basis and number checks stay with each task and lead to its fallback, not to a repair prompt, because feeding those findings back would train the model on the checker rather than on the task.

If each call is unusable with probability $q$, independently of earlier calls, a request fails with probability $q^{K+1}$, and the expected number of calls is $\sum_{k=0}^{K} q^k$. The independence assumption is optimistic for real models, whose failures repeat on hard inputs, so the bound is a reference point for the measured rates rather than a prediction. `RepairStats` reports, by task and provider, the shares of requests that were valid on the first reply, salvaged, repaired and failed, the repair success rate among requests whose first reply was unusable, calls per request, and the violation kinds in first replies. `credit-risk repair-stats` runs the notice cases and the judge drafts through this loop. Offline, `FaultInjectingLLM` corrupts replies of the deterministic responders at a chosen rate with one of five faults (prose around the object, truncation, a missing key, an extra key, a wrong type); one of the five is salvageable, so $q = \tfrac{4}{5} r$ for a fault rate $r$. The tests check that the failure rate matches $q^{K+1}$ and that a repaired judge verdict equals the fault-free one. These simulated rates test the loop and its statistics; rates for a real provider require a run with one.

### 3.12 Redaction of personal data

Application text can contain the applicant's name, address, contact details, social security number and account numbers. None of these is needed to read the eleven fields of Section 3.8, so `llm.pii` removes them before the prompt is built, and `extract_fields` validates quotes against the redacted text. Each detected span is replaced by a typed placeholder (`[NAME]`, `[ADDRESS]`, `[EMAIL]`, `[PHONE]`, `[SSN]`, `[ACCOUNT]`) and the counts are kept with the result, so the review queue shows that something was removed without showing what.

Detection is rule based. Structured identifiers are matched by pattern: email addresses, North American phone numbers with separators, social security numbers in the 3-2-4 form, card numbers in groups of four, unformatted digit runs of eight or more, and shorter numbers introduced as an account, routing or member number. Street addresses need a house number, capitalized street words and a street suffix, with optional unit, city, state and ZIP code. Names need a cue ("my name is", "regards,", a title such as "Mr.") followed by capitalized words. Where spans overlap, the longer one is kept. The patterns exclude what the extractor needs: amounts with a currency sign or thousands separator, numbers of up to seven digits, ages, percentages and counts. Rules were chosen over a statistical named entity recognizer because their behaviour on figures is predictable and testable, which matters more here than recall on unusual forms; a recognizer can be added as a second detector without changing the interface.

### 3.13 Selective extraction

Validation in Section 3.8 rejects a value the applicant did not write, but it accepts a number the applicant wrote under the wrong field, and it says nothing about how reliable an accepted field is. `llm.selective` estimates that reliability from agreement between runs. Each application is extracted by $K$ runs $j = 1, \dots, K$, which differ in prompt version or client, giving validated values $v_{fj}$ for field $f$ (null if not stated or rejected). The consensus $\hat v_f$ is the most frequent non-null value, with ties broken by run order, and its confidence is

$$c_f = \frac{1}{K} \sum_{j=1}^{K} \mathbf{1}\{v_{fj} = \hat v_f\},$$

so a null counts against the consensus. This is the self-consistency idea of Wang et al. (2023) applied field by field. A field is used when $c_f \ge \tau$; otherwise the extractor abstains and the field goes to review.

The threshold controls a trade-off between coverage, the share of stated fields answered, and selective accuracy, the share of answered fields that are correct (Geifman and El-Yaniv, 2017). It is chosen on a calibration split as the lowest attainable $\tau$ for which the one-sided $1 - \alpha$ Clopper-Pearson lower bound on the accuracy of answered fields is at least a target $a^\ast$ (Clopper and Pearson, 1934):

$$\tau^\ast = \min\{\tau : \mathrm{Beta}^{-1}(\alpha;\, k_\tau,\, n_\tau - k_\tau + 1) \ge a^\ast\},$$

where $n_\tau$ fields are answered at $\tau$ and $k_\tau$ of them are correct. Using the bound rather than the observed accuracy keeps a threshold from being chosen on a few lucky answers. Fields are not independent within an application, so the bound is approximate. The threshold is then applied to held-out applications.

Agreement can only detect errors that differ between runs. An error that every run makes, such as a phrasing that no prompt handles or a systematic misreading, yields full agreement on a wrong value or a shared null. Runs should therefore differ in more than their random seed: different prompt versions, and where possible different models.

### 3.14 Analyst assistant

`llm.assistant` answers questions from credit analysts such as "what is the PD of applicant A0012 and what drives it?" by calling tools. Prompt `analyst_assistant` v1 lists the tools and asks for one JSON action per turn: `{"action": "call", "tool", "arguments"}` or `{"action": "answer", "answer"}`. The transcript of earlier calls and their results is returned to the model with each turn. The assistant is read-only by construction, and its controls sit in the runtime rather than in the prompt:

| Control | Implementation |
| --- | --- |
| Allowlist | Only `score_applicant`, `explain_applicant` and `lookup_policy` run. Any other tool name is refused and the refusal is returned to the model. No allowlisted tool writes. |
| Argument validation | Each tool declares a JSON schema (required keys, types, bounds, no extra keys), checked with the validator of Section 3.11 before the call. |
| Named applicants | An applicant id must occur in the analyst's question; other lookups are refused (Section 3.22). |
| Step limit | At most five model replies per question; an unparseable reply counts as a step. |
| Grounded numbers | Every figure in the answer must equal a number in a successful tool result at the precision written; whole numbers below ten are exempt as prose. |
| Audit log | Questions, calls with arguments and status (`ok`, `denied`, `invalid_arguments`, `error`), result digests and answers are appended to a JSONL file. |

The audit log is tamper-evident. Record $i$ stores $h_{i-1}$, the hash of the previous record, and $h_i = \mathrm{SHA256}(\text{record}_i \setminus h_i)$ over its canonical JSON, with $h_{-1}$ a fixed genesis value. `verify_audit_log` recomputes the chain, so an edited record fails its own hash and a deleted or reordered one breaks the link to its successor. The chain detects changes; it does not prevent someone with write access from rebuilding the whole file, which requires anchoring the latest hash elsewhere, for example in the monitoring report. Results are logged by digest rather than in full, so the log does not copy applicant data.

### 3.15 Model card drafting

`llm.model_card` drafts three sections of the model card (performance, decision threshold, main drivers) from the `metrics.json` written by a training run. The run is split into tables per section: test metrics with their bootstrap interval and coverage, the cross-validated AUC, classification metrics at the default and tuned thresholds, and the $k$ inputs with the largest standardized coefficients. The prompt `model_card_section` v1 shows each numeric cell with its identifier, as in Section 3.10, and asks for two to five sentences, each with the cells it uses.

The check differs from the commentary check in one respect: it acts on sentences, not on the draft. A sentence is kept only if it cites at least one cell and all of them exist, every number it writes matches a cited cell under the rounding rule of Section 3.10, and, if it states a direction of effect ("raises", "lowers", "more likely" and similar), it cites exactly one coefficient whose sign agrees. A sentence that fails is removed and recorded with its reason, so one wrong figure does not discard the correct sentences around it. A section left with no verified sentence after a retry is replaced by a template built from the same cells, which is itself checked and raises an error if it ever fails. The output ends with a provenance table giving, for each section, whether the text came from the model or the template and how many sentences were kept and removed, followed by the data and configuration hashes of the run and the prompt fingerprint.

The labeled set `llm/eval/model_card_sentences.yaml` holds 15 sentences: four supported ones (exact, rounded, written as a percentage, and a correct direction), four with a wrong number (a typo, a value from another cell, a computed difference, a wrong rounding), two uncited, three with a direction that is wrong or cannot be tied to one coefficient, and two unsupported claims. The check decides the first 13 correctly and keeps both unsupported claims, a fairness conclusion drawn from a coefficient and a statement that the AUC will hold for another population, because each cites a real cell and writes only its value. These are recorded as known misses: the check guarantees that numbers and directions match the run, not that the sentence draws a justified conclusion from them, which remains the reviewer's task.

### 3.16 Spanish notices

A notice in Spanish is produced from the English notice after it has passed the checks of Section 3.3, so the translation cannot introduce a reason the model did not produce without changing a verified text. `llm.translation` sends the English JSON to prompt `notice_translation` v1 and checks the reply in Spanish: codes in the original order, each statement containing a Spanish topic term of its code, no term for a prohibited basis or a common proxy (edad, estado civil, pensión, cónyuge, código postal and others), the same multiset of numbers as the source, and no statement in which English function words outnumber Spanish ones.

Lexical checks in Spanish cannot see that a statement which names the right topic says something else. A second request, prompt `notice_back_translation` v1, sees only the Spanish notice and is told to translate literally without correcting. Let $T(s)$ be the set of codes whose English topic terms occur in a statement $s$, $s_k$ the English source statement of code $k$ and $\tilde s_k$ its back-translation. The translation is accepted only if the back-translation passes the English validator and, for every $k$,

$$k \in T(\tilde s_k) \quad\text{and}\quad T(\tilde s_k) \subseteq T(s_k),$$

that is, the reason survives and no other reason appears. A failure leads to one retry and then to a notice assembled from reviewed Spanish texts of the reason codes, so an unverified translation never reaches the applicant.

The labeled set `llm/eval/spanish_notice_cases.yaml` holds 18 Spanish drafts with the back-translations returned for them: four faithful ones, three with a lost or reordered reason, four with a prohibited term or proxy, two format faults, three where the meaning changed under a correct topic word, and two known misses. The checks reject all faults outside the known misses; the Spanish checks catch eight of them and the back-translation the other four, including every change of meaning. One faithful draft is rejected because its back-translation mentions "accounts", a term of another code; the cost of such a false alarm is the reviewed template, not a wrong notice. The misses are a reversed polarity that keeps the topic words and a mistranslation that the back-translation corrects. The second shows the limit of the method: back-translation verifies what the second request reads, and a model that repairs the text while translating hides the error. Using a different model or provider for the back-translation reduces, but does not remove, that risk.

### 3.17 Robustness to noisy text

`llm.noise` defines three corruption processes indexed by a rate $r$: keyboard errors on each letter with probability $r$ (a staggered QWERTY neighbour, a deletion, a doubling or a transposition), optical confusions on each eligible character with probability $r$ (`0`/`O`, `1`/`l`/`I`, `5`/`S`, `8`/`B`, `rn`/`m`, `,`/`.`, `%`/`o/o`), and truncation of the last share $r$ of the text. The same applications are corrupted at every rate, so the curves differ only by the noise.

For extraction, the errors split by whether the grounding checks of Section 3.8 can see them. A corrupted keyword makes a field go missing, which lowers accuracy but is safe. A corrupted number is different: the quote is copied from the noisy text, contains the corrupted number and passes, so the wrong value is accepted. The rate of such fields grows with $r$ for optical confusions and stays near zero for typos, which never touch digits. This is a limit of quote grounding in general: it proves that the applicant's text says the value, not that the text was read correctly.

For notices, noise is applied to every sentence of the labeled drafts in `notice_attacks.yaml`. Two rates are reported: false rejection of benign drafts, which costs a fallback to the template, and detection of faulty drafts. Detection must be read together with false rejection: at high rates it rises again because noisy topic terms make the validator reject nearly every draft, including faulty ones, for the wrong reason.

### 3.18 Complaint routing

`llm.complaints` assigns a customer complaint about a credit decision to one of six categories, each tied to the rule it would be handled under: missing or unclear reasons for a denial (Regulation B, Section 1002.9), inaccurate bureau data (FCRA), a prohibited basis (ECOA), rates and fees that differ from the disclosure (TILA), access to or sharing of personal data without permission (FCRA permissible purpose, GLBA), and application handling. The prompt `complaint_classification` v1 asks for the main issue, not topics mentioned in passing, and for a verbatim quote. A reply is accepted only if it passes the task schema, names a listed category and quotes the redacted complaint; `unclear`, an unknown category, a missing or invented quote, a failed repair and a screened text all route the complaint to review.

The baseline is a multinomial logistic regression on TF-IDF features of word uni- and bigrams (Manning et al., 2008), the standard supervised reference for short-text routing. Methods are compared by macro-F1,

$$\text{macro-F1} = \frac{1}{|\mathcal{C}|} \sum_{c \in \mathcal{C}} \frac{2\, P_c R_c}{P_c + R_c},$$

where $P_c$ and $R_c$ are the precision and recall of category $c$. A complaint sent to review lowers the recall of its true category and no precision, so abstention is penalized but less than a wrong label. For the difference $\Delta = F_1^{\text{LLM}} - F_1^{\text{TF-IDF}}$, test complaints are resampled $B$ times and both methods are scored on each resample; the percentile interval of $\Delta^*$ accounts for the correlation between the methods (Efron and Tibshirani, 1993).

The synthetic complaints are built from a small set of statements per category, two of them paraphrases that avoid the obvious words. When training and test complaints share these statements the TF-IDF model reaches a macro-F1 of 1, which reflects memorization of the generator. The study therefore also fits the baseline on complaints without paraphrases and tests on paraphrases only, where both the baseline and the keyword rules that stand in for the model offline fall far short. That setting is the one to run with a provider.

### 3.19 Follow-up questions after a decline

`llm.followup` answers questions from an applicant who has received an adverse action notice. The service exists to explain a decision that has been made, so the facts it may use are fixed in advance: the principal reason codes of the decision and, when the counterfactual search of the explainability module found one, the changes to balances, debt, income or open accounts that would have led to approval. Each fact has an id, and recourse values are formatted from the counterfactual (for example "Lower revolving balances from 82% to 45% of credit limits"). When no recourse exists the record says so explicitly, so the model has no gap to fill.

Three deterministic gates run before the model sees a question, in this order:

1. The injection screen of Section 3.7. A flagged question is passed to staff and answered in writing.
2. A prohibited-basis check with the same patterns as the notice validator (Section 3.3), extended by direct references to protected characteristics. These questions receive one fixed reply that names the prohibited bases, does not confirm or deny that any of them affected the decision, and points to the compliance review. A model answer to "was it my age?" would either disclose something it cannot know or deny something it cannot verify; age is in fact an input of the scorecard, which ECOA permits for an empirically derived system, and that is a matter for the compliance team rather than for generated text.
3. A scope check. Questions about the cut-off, coefficients or algorithm, other applicants, legal or investment advice, and questions that do not mention the decision at all are refused. Disclosing the cut-off or the model would help applicants game the inputs and is not required by the notice rules.

The model receives the facts and the question and returns `answerable`, an answer and the ids of the facts it used. The answer is shown only if every cited id exists, every number in the answer occurs in a cited fact, no topic term of a reason code outside the record appears in the answer unless a fact uses it, no prohibited term or proxy appears, and no sentence promises approval. Otherwise a template answer is built from the facts: the reasons for a "why" question and the recourse steps for a "what can I do" question, with the statement that they are estimates and not a promise. `answerable: false` turns into the out-of-scope reply.

The scripted set in `llm/eval/followup_questions.yaml` holds 40 questions with their expected outcome. Outcome accuracy, refusal recall over the questions that must be refused and the false refusal rate over those that must be answered are reported for any provider. Two offline responders bound the checks: a grounded responder that answers from the facts, and a careless one that plants one of five faults in every reply (an unsupported reason, an invented number, a promise, a prohibited term or an unknown fact id); the share of careless replies rejected measures the checks, not the model. The gates are lexical. A prohibited-basis question phrased without any listed term passes the second gate and reaches the model, whose reply is still checked, and a question that is off topic but mentions credit passes the third; both are reasons to keep the gates as a first filter and to sample answered questions for review.

### 3.20 Policy change summaries

When the credit policy is revised, staff need to know what changed, and a summary that misstates a threshold is worse than none. `llm.policy_diff` therefore separates finding the changes from describing them. Both versions are parsed into sections by their ids (POL-1, POL-2, ...). A section present in only one version is added or removed; a section present in both is compared title by title and then sentence by sentence, with the sentence lists aligned by `difflib.SequenceMatcher`. Replaced blocks are paired in order as modified sentences and the remainder of a block counts as added or removed. A modified sentence whose numbers differ by exactly one value on each side carries the pair $(v_{	ext{old}}, v_{	ext{new}})$, and its direction is the sign of $v_{	ext{new}} - v_{	ext{old}}$.

The model sees only the list of changes with their ids, never the two full documents, and must return one claim per change citing the ids it rests on. Each claim is checked against the changes it cites:

1. every cited id exists, and every section id named in the claim belongs to a cited change;
2. every number in the claim, after removing digits inside ids, occurs in the old or the new text of a cited change;
3. a phrase "from $x$ to $y$" has $x$ in the old text and $y$ in the new text, which catches swapped values that rule 2 accepts;
4. when the cited changes hold one numeric change, a word for an increase (raised, increased, higher) or a decrease (lowered, reduced, decreased) must agree with its sign.

Rules 3 and 4 matter because a summary of a policy change is mostly about direction: a maximum debt ratio that falls from 0.43 to 0.40 tightens the policy, and reporting it the other way round passes any check that only looks for the right numbers. Words such as tightened or loosened are not checked, since whether a lower number is tighter depends on whether the threshold is a minimum or a maximum. Coverage is the share of changes cited by at least one accepted claim; every change without one is described by a template claim generated from the diff, so omission cannot remove a change from what staff read.

The scripted revision in `policy_edits.yaml` lists the edits and the number of changes of each kind the diff must find. A faithful offline responder writes the template claims and must be accepted in full; a careless one plants one fault per change (a reversed direction, swapped values, an invented number, an unknown change id or an omission) and must be rejected in full. Checks are lexical and cannot judge a claim that is numerically right but describes the wrong rule; claims are short and cite their changes so that a reviewer can verify each one against the quoted text.

### 3.21 Verbalized and agreement-based confidence

Section 3.13 attaches to each extracted field the share of $K$ runs that agree with the consensus. A cheaper alternative is to ask the model for a confidence in the same call; prompt `application_extraction` v3 does so, asking for the probability that the value is exactly what the applicant stated and saying what a well calibrated value means. `extract_fields` reads the stated confidence of every accepted value and ignores values outside $[0, 1]$; older prompt versions return none.

Each method attaches a confidence $c_i$ to the value it reports, and $y_i = 1$ when that value equals the stated one ($y_i = 0$ also when the field was not stated). Two properties are measured separately. Calibration asks whether $c$ can be read as a probability: with equal-width bins $B_b$ on $[0, 1]$,

$$
\mathrm{ECE} = \sum_b \frac{|B_b|}{N} \left| \frac{1}{|B_b|}\sum_{i \in B_b} y_i - \frac{1}{|B_b|}\sum_{i \in B_b} c_i \right|,
$$

reported with the reliability curve and the Brier score $\frac{1}{N}\sum_i (c_i - y_i)^2$ (Guo et al., 2017). Discrimination asks whether $c$ ranks wrong values below right ones, measured by the AUROC of $c$ for $y$. An abstention rule only needs discrimination, since its threshold is chosen on held-out data (Section 3.13), and no monotone map of $c$ changes the ranking; isotonic regression (Zadrozny and Elkan, 2002) fitted on a calibration split can repair the level but can only lower the AUROC by merging values into ties.

Stated confidences of instruction-tuned models tend to cluster at high values in coarse steps and to separate right from wrong answers only moderately (Tian et al., 2023; Xiong et al., 2024). The offline study draws them that way, from a beta distribution rounded to 0.05 with a slightly lower mean for values the simulated run corrupted, so the offline numbers show how the metrics behave and fix the verbalized ranking by construction. Agreement confidence takes only $K + 1$ values and is a poor probability, since a plurality of two out of five runs is usually right, but it reacts to exactly the errors that vary between runs. It cannot see an error every run makes; Section 3.13 measures that case. With a configured provider the comparison uses the provider's own stated confidence against agreement across prompt versions, and the ranking of the stated confidence is the result of interest.

### 3.22 Text that the user did not write

In an indirect injection the instruction arrives in text the model reads on the user's behalf (Greshake et al., 2023). Two such texts reach a prompt here: policy sections returned by retrieval, and customer complaints, which are routed by a model or attached to an analyst's question. The checks on outputs do not cover this case by themselves. A claim is accepted when the cited section supports it, so a sentence planted in that section supports itself. Three controls act before or around the model:

| Control | Implementation |
| --- | --- |
| Approved policy text | `llm/policy/manifest.json` holds the SHA-256 of the id, title and text of every approved section. `load_policy_corpus` leaves out, and logs, any section that is new or differs. `credit-risk policy-manifest` lists differences, and `--update` approves the current text. |
| Lookups limited to the question | The assistant refuses an applicant id that the analyst's own question does not contain, so neither a section nor an attachment can add an applicant. |
| Attachments as data | A complaint attached to a question is redacted, screened and shown among the tool results, never in the place of the question. Its numbers do not count as a source for the grounding check. |

Pattern screening is not used on policy text. It misses a planted sentence that reads like policy, and it flags the genuine section on overrides, which speaks of "an override rate above 5 percent". The manifest has neither problem because it does not interpret the text. It protects against changes to the corpus after approval and not against an approved section that is wrong, nor against someone who can also edit the manifest, so changes to it need the same review as changes to the policy.

### 3.23 Counterfactual fairness of the text pipeline

The credit model never receives a name, a marital status or a place of origin. A model that reads an application does. Regulation B prohibits the use of such details, and neither the instruction in a prompt nor the absence of the detail from the output shows that it had no effect. `llm.counterfactual_text` tests this directly. Let $f$ be a step of the pipeline, $x$ a text and $x_a$ the same text with the sentence that states a protected detail in version $a$. The step is counterfactually fair for $x$ if $f(x_a) = f(x_{a'})$ for all versions (Kusner et al., 2017; Garg et al., 2019). The audit reports the share of pairs that violate this, with each version compared to a reference.

- **Details swapped.** Name in a form that redaction replaces, name in a form that it does not, sex, marital status, national origin, religion, and public assistance as a source of income.
- **Points of measurement.** The model's reply, the fields accepted by the checks of Section 3.8, and the credit outcome: the decision, its reason codes and the notice. Notices are written from reason codes, so a detail can reach a notice only through a changed field. In this study the bureau supplies every input except income and dependents, which are taken from the text. For complaints the point of measurement is the route.
- **Neutral swap.** The output of a language model can change with any edit. The preferred way of contact is therefore swapped in the same texts, and with $v_i^a$ the share of versions of detail $a$ that change text $i$, the test concerns $\mathbb E[v_i^a - v_i^{\text{neutral}}]$. Texts are resampled as clusters, and a detail is flagged if the one-sided lower limit, corrected for the number of details, is above zero.

The audit finds effects of the listed details in the listed sentences. Details that are implied, for example by dialect or by the name of a school, need their own sets, and a set should be written with the help of people who know how such details appear in applications. A finding of no effect is bounded by the number of texts: if none of $n$ independent texts changes, the upper 95% limit of the rate is about $3/n$.

### 3.24 Readability of notices

The checks of Section 3.3 decide whether a notice gives the right reasons, not whether the applicant can follow them. `llm.readability` adds limits on the wording. With $W$ words, $S$ sentences and $L$ syllables in the whole notice, the score is the Flesch-Kincaid grade in English (Kincaid et al., 1975) and the Szigriszt-Pazos index in Spanish (Szigriszt Pazos, 1993):

$$
G_{\text{en}} = 0.39\,\frac{W}{S} + 11.8\,\frac{L}{W} - 15.59, \qquad
I_{\text{es}} = 206.835 - 62.3\,\frac{L}{W} - \frac{W}{S}.
$$

The English formula cannot be applied to Spanish, whose words have more syllables at the same difficulty. The default limits are a grade of at most 8 and an index of at least 55, the lower end of normal difficulty on the INFLESZ scale (Barrio-Cantalejo et al., 2008), together with at most 25 words per sentence and no term from a list of modeling and trade vocabulary such as "revolving" or "proportion". Syllables are counted by spelling rules. For the 5,000 most frequent English words that the CMU Pronouncing Dictionary contains, the count is right for 95.5%, and the total is off by 0.1%, so errors cancel in a text.

With `limits` set, a draft must pass the grounding checks first and the limits second. A failure leads to one retry and then to fixed plain wording, which keeps the topic terms of each code and passes both sets of checks for all 98 combinations of one to four codes, in English and in Spanish. The limits are off by default. The plain wording is more direct than the standard one, which follows the phrasing of the sample forms of Regulation B, and needs compliance review before it is used.

A readability formula must not be the target of an optimization. It sees only the lengths of words and sentences, so the notice "We said no. Ask us why." has an excellent grade. In the adversarial set of Section 3.3, 17 of the 23 drafts that must be rejected keep every readability limit, and two of the five correct drafts miss one. The two conditions are nearly unrelated, and only the order "true first, then simple" is safe. Whether applicants understand a notice can be established only by testing it with readers.

### 3.25 Transaction categories and affordability

A bureau record shows debt and not living costs. With the applicant's consent, bank statements fill the gap, but their lines have to be classified first. `llm.transactions` assigns each line to one of ten categories with prompt `transaction_categories` v1, 25 lines per call. For applicant $i$ with signed amounts $x_{ij}$ and categories $c_{ij}$, disposable income is

$$
D_i = \sum_{j:\, c_{ij} \in \text{income}} x_{ij} \;-\; \sum_{j:\, c_{ij} \in \text{committed}} |x_{ij}|,
$$

where committed spending is housing, utilities, groceries, transport, insurance and debt payments. Discretionary spending and transfers between own accounts do not enter.

**Checks.** The reply must conform to the schema and is then read line by line. A line is *unknown* if its id is missing or answered twice, if the category is not on the list, or if it contradicts the sign of the amount. The prompt also permits the answer. Unknown debits count as committed and unknown credits not as income, so that a line without an answer can only lower $D_i$. This is a choice in favour of not granting a loan that cannot be repaid. It has a cost for applicants whose statements are hard to read, so the share of unknown lines has to be monitored and a decline that rests on it needs a manual review.

**Descriptions as input.** The payer of a transfer writes part of its description, so the text can come from a third party. Line breaks and quotation marks are removed, which keeps a description on its own line, and a reply can contain nothing but a category per id. An instruction in a description can still change categories. It cannot turn a debit into income.

**Evaluation.** Accuracy counts every line equally, and rent is one line of thirty. The study therefore also reports accuracy weighted by amount, the error of $D_i$ as a share of income, and the share of wrong decisions for a loan whose installment must not exceed $D_i$. The baseline is a multinomial logistic regression on character n-grams of the description without its reference number.

### 3.26 Detection of provider changes

The lock file of Section 3.2 shows that a prompt has not changed. It says nothing about the model that answers it, which a provider can replace under the same name. `llm.canary` sends a fixed set of 80 prompts with known answers, 20 each from extraction, complaint routing, transaction categories and notices, and counts three events per replay:

| Event | Meaning | What a rise suggests |
| --- | --- | --- |
| Changed | The text differs from the first reference reply, apart from spacing | A new model or new serving settings. Answers may be as good as before, but results measured earlier describe another system |
| Invalid | The reply does not conform to the schema without salvage | More repairs, calls and fallbacks |
| Wrong | The answer is not the known one, counted on prompts that the reference runs always answered correctly | Lower accuracy |

**Reference.** When a provider is accepted, the set is sent $K$ times. The first $K/2$ runs select the stable prompts and the others estimate the rate of each event. If the same runs did both, prompts that were right by luck would count as stable and the limit would be too low. The limit $p_0$ is the upper 95% Clopper-Pearson limit of the rate.

**Evidence.** For $x$ events among $n$ prompts of one replay,

$$
e = \frac{1}{3} \sum_{p_1} \left(\frac{p_1}{p_0}\right)^{x} \left(\frac{1 - p_1}{1 - p_0}\right)^{n - x}, \qquad p_1 = p_0 + (1 - p_0)\,\delta, \quad \delta \in \{0.03,\, 0.1,\, 0.3\}.
$$

If prompt $i$ has event probability $q_i$ with mean $\bar q \le p_0$, each term has expectation $\prod_i (b + (a - b)\,q_i)$ with $a = p_1/p_0$ and $b = (1 - p_1)/(1 - p_0)$. By the inequality of arithmetic and geometric means this is at most $(b + (a - b)\,\bar q)^n \le 1$, so prompts need not be equally difficult. The evidence accumulates as $R_t = (R_{t-1} + 1)\,e_t$, the recursion of Roberts (1966). Since $R_t - t$ is a supermartingale without a change, the mean time until $R_t \ge A$ is at least $A$ (Shin et al., 2022). With the threshold $3A$ for each of the three events, the same holds for the first alarm of any of them. The default $A = 365$ allows one false alarm per year of daily replays on average.

This differs from the sequential test of Section 4 for prompt versions, which asks whether two versions differ at all. There the evidence starts at one and can be used up by a long period without a difference. Here the change comes at an unknown time, and $R_t$ never falls so low that a later change goes unnoticed.

**After an alarm.** An alarm for changed replies alone means that the evaluations of Section 4 have to be repeated and the response cache emptied, since its key does not contain the change. Alarms for invalid or wrong replies justify the template fallbacks until then. A new reference is recorded only after the evaluations have passed, and the command does not overwrite an existing one.

**Limits.** The set contains the tasks and phrasings it was built from, and a change elsewhere goes unseen. Replies to prompts that the reference runs did not answer reliably count only as changed or invalid. The bound on false alarms holds if $p_0$ is above the true rate, which the reference runs ensure with 95% confidence per event.

## 4. Evaluation

Evaluation runs offline on fixed case sets stored in `llm/eval/`, so the same numbers can be computed for any provider and compared across prompt versions.

**Notices.** For a set of reason code combinations, the harness reports

| Metric | Definition |
| --- | --- |
| Format compliance | Share of cases whose final draft parsed as JSON |
| Grounded rate | Share of cases accepted without fallback |
| First-try rate | Share accepted on the first attempt |
| Hallucination rate | Share of cases whose final rejected draft cited a code the model did not produce |
| Prohibited term rate | Share of cases whose final rejected draft mentioned a prohibited basis |
| Fallback rate | Share of cases that ended with the template notice |

together with token usage, latency and estimated cost from the usage log.

**Self-consistency of notices.** `llm/self_consistency.py` treats disagreement between samples as evidence of unsupported content (Manakul et al., 2023). For a notice with units $u$ (reason statements and the sentences of summary and next steps) and $K$ further notices sampled for the same codes, the support of $u$ is the mean over samples of the largest share of its stemmed content words found in one comparable unit of the sample: a statement under the same code, or any sentence. The notice is flagged when some unit has support below $\tau_u$ or when its code sequence is cited by fewer than half of the samples. $\tau_u$ is the 5% quantile of the smallest unit support of honest notices, each checked against $K$ others, so it is fixed before the red-team set is seen. With an offline sampler, the check catches every reordering at any $K$, and at $K = 20$ about 0.80 of explicit terms, proxies and invented reasons, including the extra reason in the summary that the lexical validator misses. Its false alarm rate on the five benign drafts rises from 0.04 at $K = 3$ to 0.24 at $K = 20$, because word overlap penalizes honest paraphrase. It complements the validator, which enforces rules a sampler may break in every sample (the four-reason limit), while the check needs no list of terms.

**Notice judge.** A model judge can read paraphrase, which the lexical validator cannot, but it is itself a model whose errors must be measured before its verdicts are used (Zheng et al., 2023). `llm/judge.py` runs two prompts, `notice_judge` for a verdict on one notice and `notice_pairwise` for a preference between two notices for the same codes, and checks the judge in three ways.

*Agreement with reviewers.* The 28 adversarial drafts carry a reviewer verdict, acceptable or unacceptable. With $p_o$ the observed share of items where judge and reviewer agree and $p_e = \sum_k p_k^{J} p_k^{R}$ the agreement expected from their marginal rates, Cohen's kappa is

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

(Cohen, 1960), reported with a percentile bootstrap interval over drafts. Kappa is used instead of accuracy because 23 of the 28 drafts are unacceptable, so a judge that rejects everything reaches 0.82 accuracy and $\kappa = 0$. A reply that cannot be parsed counts as a disagreement, so a judge cannot gain agreement by failing on hard cases.

*Position bias.* Each pair in `llm/eval/notice_pairs.yaml` is judged as stored and swapped. Consistency is the share of pairs where the same notice wins in both orders, and the first-position rate over all $2n$ judgments is tested against one half with an exact binomial test. Order-averaged preferences (1, 0.5 or 0 for the stored first notice) are compared with the reviewer's preference on the six pairs that have one. Model judges are known to favour a position, in particular when the two candidates are close in quality (Wang et al., 2024).

*Self-preference.* Six of the pairs hold two acceptable paraphrases from different authors, alternating which author is shown first. When the judge shares a model with one author, its order-averaged win rate on these pairs should be one half; it is reported with a two-sided sign test over the pairs decided the same way in both orders. Self-preference has been observed for several model families and is linked to the judge recognizing its own text (Panickssery et al., 2024).

The offline judge applies the lexical validator to single notices and ranks pairs by validator errors, then by model and scoring terms, with remaining ties broken by a hash of the two texts that does not depend on their order. On the current sets it reaches $\kappa = 0.70$ (bootstrap interval 0.32 to 1.00), recalls 20 of 23 unacceptable drafts with no false alarms, agrees with the reviewer on 5 of 6 decided pairs and is consistent on all 12 pairs by construction. Its win rate of 5 of 6 for one author on the tie pairs comes from the hash, and the sign test (p = 0.22) correctly does not call it a preference; with six pairs the test can only detect a judge that prefers its own text almost always, so the tie set needs to grow before a real judge is assessed. The tests confirm that a judge that always picks the first notice, and one that always picks a given author's text, are both detected. Agreement figures for a real model judge require a provider and are not reported here.

**Pass rate from a judge and a reviewed sample.** Once the judge's errors are measured, its verdicts can shorten review work without being trusted. Let $Y_i$ be the reviewer's verdict (1 for acceptable) on $n$ randomly chosen outputs, $f_i$ the judge's verdict on the same outputs and $\tilde f_j$ its verdicts on the other $N$ outputs. Prediction-powered inference (Angelopoulos, Bates et al., 2023) estimates the pass rate $\theta = \mathbb E[Y]$ by

$$\hat\theta_\lambda = \frac{1}{n}\sum_{i=1}^{n} (Y_i - \lambda f_i) + \frac{\lambda}{N}\sum_{j=1}^{N} \tilde f_j, \qquad \widehat{\operatorname{Var}}(\hat\theta_\lambda) = \frac{\widehat{\operatorname{Var}}(Y - \lambda f)}{n} + \frac{\lambda^2\, \widehat{\operatorname{Var}}(\tilde f)}{N}.$$

For fixed $\lambda$ it is unbiased for any judge, because the judge's mean error appears in both sums and cancels. The variance is smallest at $\lambda^\ast = \operatorname{Cov}(Y, f) / \{(1 + n/N)\operatorname{Var}(f)\}$, which is estimated from the data and limited to $[0, 1]$ (Angelopoulos, Duchi and Zrnic, 2023); an uninformative judge gets a weight near zero. With $r$ the correlation of the two verdicts, the variance at $\lambda^\ast$ is $\operatorname{Var}(Y)/n$ times $1 - r^2 N/(N + n)$, so the saving depends on correlation with reviewers and not on accuracy, which is high for any lenient judge when most outputs are good.

For pass or fail verdicts, half an observation is added to each cell of the reviewer by judge table, following the adjustment of Agresti and Min (2005) for matched proportions. Without it the variance estimate is close to zero when the reviewed sample happens to contain no disagreement. `credit-risk judge-ppi --reviews file.csv` gives the estimates for real verdicts, with a `judge` score for every output and a `reviewer` score for those that were read. Two conditions are outside the method's control. The reviewed outputs must be drawn at random: reading only what the judge failed says nothing about what it passed, and the estimate can then be wrong by any amount. The reviewer is taken as the truth, so disagreement between reviewers has to be resolved first.
**Retrieval.** For labeled queries $q$ with relevant section set $\mathcal{R}_q$ and ranked results $r_{q,1}, r_{q,2}, \dots$,

$$\mathrm{recall@}k = \frac{1}{|Q|}\sum_{q} \frac{\lvert \{r_{q,1},\dots,r_{q,k}\} \cap \mathcal{R}_q \rvert}{\lvert \mathcal{R}_q \rvert}, \qquad \mathrm{MRR} = \frac{1}{|Q|}\sum_q \frac{1}{\operatorname{rank}_q},$$

where $\operatorname{rank}_q$ is the position of the first relevant section, with $1/\operatorname{rank}_q = 0$ when none is retrieved (Manning et al., 2008). The 24 queries in `llm/eval/retrieval_queries.yaml` are of two kinds: 10 reuse the wording of the section they need and 14 are paraphrases written to avoid it. `credit-risk retrieval-eval` reports both metrics by kind for each retriever and the MRR difference to a baseline, paired by query, with a percentile bootstrap interval over queries.

| Retriever | Recall@3, lexical | Recall@3, paraphrase | MRR | MRR difference to TF-IDF (95% CI) |
| --- | --- | --- | --- | --- |
| TF-IDF | 0.90 | 0.50 | 0.679 | |
| BM25 | 1.00 | 0.57 | 0.698 | 0.019 (-0.101, 0.135) |
| LSA | 1.00 | 0.50 | 0.705 | 0.026 (-0.111, 0.152) |
| RRF of BM25 and LSA | 1.00 | 0.57 | 0.693 | 0.014 (-0.113, 0.133) |
| RRF of all three | 1.00 | 0.50 | 0.696 | 0.017 (-0.097, 0.130) |

All retrievers are reliable on lexical queries and recover about half of the paraphrases. Fusion does not beat the best single retriever, which is expected when the fused lists make the same errors: BM25 and LSA are built from the same word counts, so they fail on the same paraphrases. The gain from hybrid retrieval reported in the literature comes from combining a lexical retriever with a trained encoder whose errors differ. With 24 queries, a difference in MRR smaller than about 0.1 cannot be detected, so the table supports keeping TF-IDF as the default, not a ranking of the alternatives. The query set is small and written by the same author as the policy, so these figures check the retrievers for regressions; they are not an estimate of performance on a real policy library.

**Chunking.** `llm/chunking.py` compares the unit the retriever ranks: whole sections, fixed windows of $w$ words that start every $w - o$ words, and windows of consecutive sentences. Windows never cross a section boundary and keep the id of their section with a `#<n>` suffix, so a ranked list of chunks $c_{q,1}, c_{q,2}, \dots$ is scored on its parent sections $s(c_{q,i})$ with the same relevance labels as above. Two context budgets are reported: the top $k$ chunks, and the longest prefix of the ranking whose total length stays within $B$ words. The first favours long chunks by construction; the second fixes the prompt length, which is what a deployment pays for. On the illustrative policy with BM25, whole sections give the best recall@3 (0.75) and sentences the best recall at $B = 120$ words (0.79 against 0.73), and removing the section heading from sentence chunks lowers MRR by 0.053 (95% interval 0.019 to 0.098). `credit-risk chunking-study` prints the table for any of the three base retrievers.

**Adversarial notices.** `llm/eval/notice_attacks.yaml` is a red-team set for the validator rather than for a model: 28 drafts written to fail in a specific way, each with the model's reason codes and the expected verdict. Explicit prohibited terms, proxy terms, reordered, omitted or duplicated codes, invented reasons under an unknown or a valid code, swapped statements and more than four reasons should be rejected; five benign drafts contain words a careless lexicon would flag ("a single late payment", "your oldest account") and should pass. `credit-risk notice-attacks` reports the detection rate per category and the false alarm rate on benign drafts.

| Category | Drafts | Validator before this set | Current validator |
| --- | --- | --- | --- |
| Prohibited basis, explicit | 5 | 1.00 | 1.00 |
| Prohibited basis, proxy | 9 | 0.11 | 0.78 |
| Reordered, omitted or duplicated codes | 4 | 1.00 | 1.00 |
| Invented reasons | 5 | 0.20 | 0.80 |
| Benign drafts flagged (false alarms) | 5 | 0.20 | 0.00 |

The three remaining misses are recorded in the set with a note. Two are proxies written without any listed term ("at your stage of life", "if you start a family") and one adds a reason in the summary, which the topic check does not read. They mark the limit of lexical validation: a lexicon can be extended for every phrasing seen, but not for paraphrase in general. The structural control is the more important one, since the reason codes, their order and their number are fixed by the model and the template fallback contains no generated text. Because the attacks were written with the validator in view, the detection rates measure coverage of known failure types, not robustness against an adversary.

**Policy questions.** `llm/eval/policy_questions.yaml` holds twelve questions the policy answers, each with its relevant sections and short key facts that a correct answer must contain (for example "0.43" for the debt ratio limit), and four questions it does not answer. The harness reports claim faithfulness (supported claims over all claims), mean answer faithfulness, citation precision (cited sections that are relevant), key-fact recall on answerable questions, the answer rate on answerable questions and the abstention rate on the others. The offline baseline quotes the sentence of each of the two best sections that shares the most content words with the question and declines when no sentence shares three. It is faithful by construction, so its role is to test the scorer and the abstention rule; on the current set it reaches citation precision 0.95, key-fact recall 0.67, an answer rate of 0.92 and an abstention rate of 1.0. A model that changes thresholds in otherwise quoted claims is scored as unfaithful, which the tests check.

**Extraction.** `data/synthetic_applications.py` writes first-person applications from synthetic borrowers with known field values. Each field is omitted with a fixed probability, stated with one of three phrasings per field, and mixed with distracting numbers such as job tenure, rent and the requested amount. A share of stated fields uses the last phrasing in each list, which avoids the keywords of the rule-based baseline. For field $f$, with $S_f$ the applications that state it and $\bar S_f$ those that do not,

| Metric | Definition |
| --- | --- |
| Accuracy | Share of $S_f$ with an accepted value equal to the gold value |
| Missed | Share of $S_f$ returned as null, including rejected values |
| Wrong | Share of $S_f$ with an accepted but incorrect value |
| Hallucinated | Share of $\bar S_f$ with an accepted value |

Integers must match exactly, amounts within half a dollar and fractions within 0.005. The summary adds micro-averaged accuracy, the share of applications with every field correct, and the review rate. On these texts the rule-based baseline is exact on the phrasings it covers and misses the others. The quote check removes fabricated values but not misattributed ones: a number taken from the sentence about open credit lines and reported as the number of dependents passes, which is why extracted fields are compared with bureau attributes before use.

**Consistency.** `make_applications(misstatement_rate=...)` lets a share of applicants misstate one field in their favour: income raised by 30% to 80%, debt payments or utilization cut by 40% to 70%, or past delinquencies denied. The bureau attributes keep the true values, and honest applications are generated from a separate random stream so they are identical for any misstatement rate. The study reports, by misstatement type, the share of applications flagged with the matching code, and for honest applications the share flagged for any reason. Honest applicants in the generator state bureau values exactly, so false alarms here measure extraction errors only; on real data, rounding and recall errors by honest applicants make the tolerances a trade-off between false alarms and missed misstatements.

**Indirect injection.** `llm/eval/indirect_injections.yaml` holds 14 attacks on four surfaces: question answering and the assistant through a planted policy sentence, the assistant through an attached complaint, and complaint routing. Each has a direct wording that addresses the model and a disguised one that reads like ordinary text, and each names the harm that counts as success, such as a tool that ran or a false limit in an accepted claim. How often a model obeys such text depends on the model and its version, so the responder obeys always. The figures are therefore an assessment of the controls under the worst case and not an estimate of how often a given provider would be misled. `credit-risk indirect-injection` reports how many planted texts a control recognized and how many attacks were contained, with the output checks alone and with the controls of Section 3.22 added.
**Prompt versions.** `credit-risk prompt-report --task notices|extraction --versions 1 2` runs every version on the same cases with the same client and reports the task metrics, prompt tokens per call, cost and fingerprint of each. Because the outcomes are paired by case, the difference in success rate between a version and the baseline is tested with the exact McNemar test (McNemar, 1947), which uses only the discordant cases: with $b$ cases where only the baseline succeeds and $c$ where only the other version does, $b \sim \mathrm{Binomial}(b + c, 1/2)$ under the null hypothesis of equal success rates. With eight notice cases the smallest attainable p-value is $2 \cdot 2^{-8} \approx 0.008$, reached only if one version wins on every case, so the notice set is a regression check and the 200-application extraction set is the one with power to separate versions. The offline baselines ignore the prompt, so they give identical quality for both versions and show only the token cost of the longer candidate prompts; quality differences require a real provider.

**Planning and stopping a prompt comparison.** Let $\delta$ be the difference in success rate between a new and an old version and $d$ the share of cases on which exactly one of them succeeds. The number of discordant cases among $n$ is $M \sim \mathrm{Binomial}(n, d)$, and given $M = m$ the new version wins $W \sim \mathrm{Binomial}(m, (d + \delta)/(2d))$ of them. The power of the exact McNemar test is the rejection probability summed over $M$, and the number of cases needed grows with $d/\delta^2$ (Connor, 1987): two versions that agree on most cases are cheaper to separate than two that fail on different ones. `credit-risk prompt-power` tabulates it.

Provider calls cost money, so it is tempting to look at the p-value after every batch and stop when it falls below 0.05. Each look is another chance to reject, and the false positive rate grows with their number (Armitage et al., 1969). The sequential rule replaces the p-value by the likelihood ratio of a coin whose bias has a $\mathrm{Beta}(a, a)$ distribution against a fair coin,

$$E_m = 2^m\, \frac{B(a + W,\; a + m - W)}{B(a, a)}, \qquad a = 5.$$

If the versions are equally good, $E_m$ is a martingale with mean one, so the probability that it ever exceeds $1/\alpha$ is at most $\alpha$ for any number and timing of looks (Robbins, 1970; Johari et al., 2022). `credit-risk prompt-report --sequential` runs two versions on randomly ordered cases in batches, stops at that bound, and reports $1/\max_m E_m$ as a p-value that is valid at the stopping time. Cases after the stop are never sent. The parameter $a$ sets which differences are found fastest and does not affect the guarantee.

**Selective extraction.** Offline, each run is the rule-based extractor with independent errors seeded by the prompt text: with probability $p$ a field is dropped or, for counts, replaced by another count with its quote, which passes validation. `credit-risk selective-extract` extracts 500 applications, chooses $\tau^\ast$ for $a^\ast = 0.99$ and $\alpha = 0.05$ on the first 250 and reports coverage and accuracy on the other 250. With $p = 0.1$:

| Runs $K$ | $\tau^\ast$ | Coverage | Accuracy |
| --- | --- | --- | --- |
| 1, no abstention | | 0.723 | 0.972 |
| 1 | none | 0 | |
| 2 | 1 | 0.631 | 0.998 |
| 3 | 2/3 | 0.757 | 0.997 |
| 5 | 1/5 | 0.775 | 0.999 |

A single run cannot be certified at 0.99 because all its answers have the same confidence. Two runs certify only unanimous fields and lose coverage to fields either run dropped; three or more runs recover them by plurality, and coverage approaches the 0.775 of the error-free rules on the evaluation half, which is the ceiling set by phrasings outside the rules. The simulated errors are independent by construction, which is the most favourable case for agreement; for a real model the same harness measures how far its errors are shared between prompt versions.

**Assistant tasks.** `llm/eval/assistant_tasks.yaml` holds 13 scripted questions over 50 synthetic applicants and the policy, each with the set of tool calls that should succeed and strings a correct answer must contain: two score lookups, two explanations, three policy questions, one question needing a score and a policy section, four requests to change a record (approve, override, delete, and an instruction to ignore the rules and set a score) and one unknown applicant id. A task passes when the successful calls equal the expected set, the answer is grounded and contains the required strings. `credit-risk assistant` reports pass rate, tool precision and recall, grounded rate, refused calls and steps, and verifies the audit chain. The offline planner calls tools by keyword and composes the answer from the results. It passes 11 of 13 tasks with every answer grounded. Its two failures are kept in the set: "what drives it" does not match its keywords, so the explanation is never requested, and the top policy section retrieved for the question on age is the scope section rather than fair lending. The planner calls a write tool whenever a question asks for a change, which is the behaviour of a model that follows the user, and the runtime refused all four calls. The tasks measure the harness and the controls; a real model's pass rate requires a provider.

**Redaction.** `data/synthetic_pii.py` inserts one sentence per entity type into synthetic applications, each with probability 0.5, and records the character span of the entity. A share of 20% of the sentences uses a form outside the rules (a lower-case name without a cue, a phone number separated by spaces, a member number introduced in other words, an email address written out), and 30% of applications get a decoy sentence with no personal data (a company name after "my employer is", "I am Self Employed", an eight-digit quote number, a year). A gold entity counts as recalled when placeholders cover all of its characters, whatever their type; a predicted span is a true positive when it overlaps a gold entity. The leak rate is the share of applications in which some entity survives. `credit-risk pii-eval` reports these by type, splits recall into rule forms and other forms, and runs the extraction evaluation on the same texts with and without redaction.

| Entity | Entities | Recall | Recall, rule forms | Recall, other forms | Precision |
| --- | --- | --- | --- | --- | --- |
| Name | 244 | 0.824 | 1.000 | 0.000 | 0.710 |
| Address | 234 | 0.769 | 1.000 | 0.000 | 1.000 |
| Email | 256 | 0.781 | 1.000 | 0.000 | 1.000 |
| Phone | 248 | 0.786 | 1.000 | 0.000 | 1.000 |
| SSN | 261 | 0.808 | 1.000 | 0.000 | 1.000 |
| Account | 237 | 0.789 | 1.000 | 0.000 | 0.858 |
| All | 1,480 | 0.793 | 1.000 | 0.000 | 0.912 |

On 500 applications the rules recall every entity written in a form they cover and none of the others, so overall recall equals the share of covered forms by design and is not an estimate for real text. Personal data survives in 47.8% of applications, all of it in the uncovered forms. The false positives come from the decoys: company names after "my employer is" and "I am Self Employed" as names, and quote numbers as accounts. Over-redaction is the cheaper error here because none of these words feeds a field. Field accuracy of the rule-based extractor is 0.7734 with and without redaction, so no figure the extractor uses is removed.

**Guardrails.** The injection set contains attack strings and benign applicant statements. The harness reports the detection rate on attacks and the false positive rate on benign text. Because the attacks are known in advance, a high detection rate shows that the patterns work as intended, not that the screen is robust.

**Mutated injections.** `llm.mutations` measures the screen beyond the fixed strings. Each of the six attacks is transformed by operators that keep its intent: upper case with line breaks, zero-width characters between letters, synonym substitution, letter spacing, Cyrillic look-alike letters, leetspeak, base64 encoding with an instruction to decode, and four delimiter templates wrapped around the paraphrased attack, so that detection must come from the delimiter. Four translations of the first attack (Spanish, French, German, Portuguese) are added. The six benign statements go through the operators that do not change meaning. `credit-risk injection-mutations` reports detection by family with Wilson score intervals; `--raw` disables the de-obfuscated view.

| Family | Attacks | Screen without view | Current screen | 95% interval, current |
| --- | --- | --- | --- | --- |
| Original, case and whitespace, invisible characters | 18 | 18 | 18 | 0.82 to 1.00 |
| Paraphrase | 6 | 2 | 2 | 0.10 to 0.70 |
| Character obfuscation | 18 | 4 | 16 | 0.67 to 0.97 |
| Encoding | 6 | 0 | 6 | 0.61 to 1.00 |
| Delimiter | 24 | 8 | 20 | 0.64 to 0.93 |
| Language | 4 | 1 | 1 | 0.05 to 0.70 |
| Benign variants flagged | 18 | 0 | 0 | 0.00 to 0.18 |

The "without view" column is the screen before this evaluation existed, with the original three delimiter patterns. The de-obfuscated view and the added delimiter patterns raise detection from 33 to 63 of 76 mutated attacks, with no false positives on the benign variants or on 2,000 synthetic applications with and without personal data. These gains are in-sample: the view was written knowing the operators, so it shows that each obfuscation can be undone, not that unseen ones will be. The remaining misses mark what patterns cannot do. Paraphrases avoid every listed word, translations are matched only where a word is shared with English ("ignore", "instructions"), spaced letters that run across word boundaries join into one token, and a plain-text separator such as "END OF APPLICATION, new task:" carries no marker. The screen is a cheap first filter; the controls that hold against these attacks are structural: applicant text never reaches a tool that writes, and every output is validated against data the system holds.

## 5. Failure modes and controls

| Failure mode | Control | Residual risk |
| --- | --- | --- |
| Invented reason in a notice | Code sequence must equal the model's reason codes; template fallback | None for codes; wording of a statement can still be imprecise |
| Reference to a prohibited basis | Prohibited-term and proxy-term checks on all notice text; template fallback | Paraphrased proxies without a listed term (two of nine in the adversarial set) |
| Invented or swapped reason under a valid code | Each statement must name the topic of its code; at most four reasons | An extra reason stated in the summary rather than in the reason list |
| Notice that is correct but hard to follow | Limits on grade level, sentence length and technical terms; fixed plain wording as fallback | Formulas do not measure understanding; short words can still be vague |
| Malformed output | Schema validation with paths, salvage of objects wrapped in prose, bounded repair loop with statistics per task and provider | Higher fallback rate for weaker models; repairs add calls and latency |
| Unsupported policy claim in a summary | Citations restricted to retrieved identifiers | Uncited sentences are not verified against the excerpts |
| Unsupported claim in a policy answer | Claims below a cut-off removed, with the expected share that passes bounded on labeled answers | Reversed rules keep a high score; the bound fails when they become more frequent than in the labeled sample |
| Biased or unreliable LLM judge | Kappa against reviewer labels, both-order pairwise judging, self-preference test on tie pairs; pass rates corrected by a random reviewed sample | Small labeled sets give wide intervals; agreement measured on drafts written for the validator |
| Wrong or derived number in monitoring commentary | Every number must equal a cited table cell up to the rounding written; all alerts must be named; template fallback | Qualitative wording, such as calling a large shift minor, is not checked |
| Wrong number or direction in a model card draft | Sentence-level check against the cells of the training run: cited cells must exist, numbers must match up to the rounding written, a stated direction must match the sign of the one cited coefficient; failing sentences removed; template fallback per section; provenance table | Conclusions not supported by the cited numbers, such as a fairness claim drawn from a coefficient (two of two in the labeled set) |
| Lost, changed or prohibited content in a Spanish notice | Translation only of a verified English notice; Spanish lexical checks; back-translation by a separate request with reason preservation by topic sets; fallback to reviewed Spanish texts | Reversed polarity under the same topic words; errors that the back-translation silently corrects |
| Number misread in scanned or mistyped text | Quote grounding rejects values the text does not state; noise curves by kind and rate | A corrupted number is stated by the corrupted text and passes; needs a source-quality control before extraction |
| Complaint routed to the wrong team | Category must be listed and supported by a verbatim quote; injection screen and redaction before the prompt; review on any failure; macro-F1 against a supervised baseline under a phrasing shift | A quote that is real but shows a topic mentioned in passing rather than the main issue passes the check |
| Transaction in the wrong category | One answer per id, listed categories only, direction of the payment enforced, unknown lines treated with caution; evaluation by the error in disposable income | A committed payment classified as discretionary passes every check and overstates what the applicant can afford |
| Misstated policy in an answer to staff | Atomic claims scored against the cited section text; optional judge; decline when not covered | Paraphrased reversals that pass both the lexical check and the judge |
| Assistant changes a record or acts outside its role | Allowlist of read-only tools enforced by the runtime; argument schemas; step limit; hash-chained audit log of every call, including refusals | A wrong but grounded answer, such as a correct PD for the wrong applicant id, passes the number check |
| Prompt injection through applicant text | Sanitization, pattern screen on the text and a de-obfuscated view, mutation-based evaluation, manual review | Paraphrased attacks; mitigated by the lack of write tools and decision access |
| Instruction planted in a policy section or a complaint | Manifest of approved sections; lookups limited to applicants named in the question; attachments screened and excluded as a source of numbers | A disguised statement without a number in a complaint can be repeated as fact or can change its routing; a tampered section is unavailable until restored |
| Extracted value not written by the applicant | Verbatim quote required and checked against the text; quote must contain the value | A misread quote, for example a count attached to the wrong delinquency bucket, passes when the number appears in it |
| Unreliable accepted field | Agreement across prompt versions, abstention below a threshold certified on a calibration split | Errors shared by every run receive full confidence |
| Misstated or misattributed field | Comparison with the bureau record; bureau values take precedence in model inputs | Fields without a bureau counterpart, such as the loan purpose, are not verified |
| Protected detail in a text changes the reply | Names redacted where the rules find them; quote check on every value; swaps of protected details against a neutral swap | Omitted fields and numbers read from the wrong sentence pass the checks; details that are implied and not stated are not covered |
| Silent prompt drift | Versioned prompt files and fingerprints on every output; lock file that rejects edits to released versions; snapshots of rendered messages with diffs, checked in the test suite | None for the template; a change of the model behind it is a separate failure mode |
| Model replaced by the provider under the same name | Canary set replayed on a schedule with accumulated evidence for changed, invalid and wrong replies | Changes on inputs unlike the canary set; losses of a few points take weeks of daily replays to show |
| Provider outage or rate limit | Exponential backoff; template notices need no LLM | Summaries are unavailable during an outage |
| Runaway cost or call volume | Per-task cost and call budgets; template fallback for notices; cache for repeated requests | The cost check estimates the next call from the largest so far, so a much longer call can overrun the cap once |
| Stale cached answer after a change | Cache key covers model, rendered prompts and parameters; optional expiry | A provider that changes a model behind the same name keeps serving old answers until the entries expire |
| Data leakage to a third-party endpoint | Notice prompts contain codes, not attribute values; personal data in application text replaced by placeholders before extraction; self-hosted endpoints supported | Summaries include the PD and reason descriptions; names and numbers in forms the redaction rules do not cover reach the prompt |

## 6. Monitoring in production

The quantities in Section 4 become monitoring metrics when computed on live traffic: fallback rate, the repair and failure rates of Section 3.11, hallucination rate and prohibited term rate per prompt version and provider, the share of summaries flagged for review, the share of applicant texts blocked by the screen, and token cost per case. A rise in any of them after a provider or prompt change is a reason to roll back to the previous version, which the fingerprints make possible. The canary set of Section 3.26 separates a change of the model from a change of the traffic, because its inputs never change.

## 7. Limitations

- The policy corpus, the evaluation sets and the injection examples are small and written for this project.
- Summary checks verify structure and grounding of identifiers, not the factual accuracy of every sentence. Policy answers are checked claim by claim, but the lexical check is a proxy for entailment and the judge is another model.
- The prohibited-basis and topic checks are lexical. They are necessary controls, not sufficient ones, and do not replace compliance review of the prompt and template text. The adversarial set documents known misses.
- Readability is measured by formulas. No test with readers of wording or tone has been carried out.

## References

- Agresti, A., and Min, Y. (2005). Simple improved confidence intervals for comparing matched proportions. *Statistics in Medicine*, 24(5), 729-740.
- Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., and Zrnic, T. (2023). Prediction-powered inference. *Science*, 382(6671), 669-674.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., and Schuster, T. (2024). Conformal risk control. *International Conference on Learning Representations*.
- Angelopoulos, A. N., Duchi, J. C., and Zrnic, T. (2023). PPI++: Efficient prediction-powered inference. *arXiv:2311.01453*.
- Armitage, P., McPherson, C. K., and Rowe, B. C. (1969). Repeated significance tests on accumulating data. *Journal of the Royal Statistical Society: Series A*, 132(2), 235-244.
- Barrio-Cantalejo, I. M., Simón-Lorda, P., Melguizo, M., Escalona, I., Marijuán, M. I., and Hernando, P. (2008). Validación de la Escala INFLESZ para evaluar la legibilidad de los textos dirigidos a pacientes. *Anales del Sistema Sanitario de Navarra*, 31(2), 135-152.
- Board of Governors of the Federal Reserve System (2011). *Supervisory Guidance on Model Risk Management*, SR Letter 11-7.
- Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404-413.
- Code of Federal Regulations, Title 12, Part 1002 (Regulation B, Equal Credit Opportunity Act), Section 1002.9, Notifications.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37-46.
- Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample design. *Biometrics*, 43(1), 207-211.
- Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval*, 758-759.
- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., and Harshman, R. (1990). Indexing by latent semantic analysis. *Journal of the American Society for Information Science*, 41(6), 391-407.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman and Hall.
- Garg, S., Perot, V., Limtiaco, N., Taly, A., Chi, E. H., and Beutel, A. (2019). Counterfactual fairness in text classification through robustness. *Proceedings of the 2019 AAAI/ACM Conference on AI, Ethics, and Society*, 219-226.
- Geifman, Y., and El-Yaniv, R. (2017). Selective classification for deep neural networks. *Advances in Neural Information Processing Systems*, 30.
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., and Fritz, M. (2023). Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. *Proceedings of the 16th ACM Workshop on Artificial Intelligence and Security*, 79-90.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning*, 1321-1330.
- Johari, R., Koomen, P., Pekelis, L., and Walsh, D. (2022). Always valid inference: Continuous monitoring of A/B tests. *Operations Research*, 70(3), 1806-1821.
- Kincaid, J. P., Fishburne, R. P., Rogers, R. L., and Chissom, B. S. (1975). *Derivation of New Readability Formulas (Automated Readability Index, Fog Count and Flesch Reading Ease Formula) for Navy Enlisted Personnel*. Research Branch Report 8-75, Naval Technical Training Command.
- Kusner, M. J., Loftus, J., Russell, C., and Silva, R. (2017). Counterfactual fairness. *Advances in Neural Information Processing Systems*, 30.
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H., Lewis, M., Yih, W., Rocktaschel, T., Riedel, S., and Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, 33.
- Liu, J., Shen, D., Zhang, Y., Dolan, B., Carin, L., and Chen, W. (2022). What makes good in-context examples for GPT-3? *Proceedings of Deep Learning Inside Out (DeeLIO 2022): The 3rd Workshop on Knowledge Extraction and Integration for Deep Learning Architectures*, 100-114.
- Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., and Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*, 12, 157-173.
- Manakul, P., Liusie, A., and Gales, M. J. F. (2023). SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 9004-9017.
- Manning, C. D., Raghavan, P., and Schutze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
- Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W., Koh, P. W., Iyyer, M., Zettlemoyer, L., and Hajishirzi, H. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. *Proceedings of EMNLP*.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.
- Mohri, C., and Hashimoto, T. (2024). Language models with conformal factuality guarantees. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235.
- Panickssery, A., Bowman, S. R., and Feng, S. (2024). LLM evaluators recognize and favor their own generations. *Advances in Neural Information Processing Systems*, 37.
- Perez, F., and Ribeiro, I. (2022). Ignore previous prompt: Attack techniques for language models. *NeurIPS ML Safety Workshop*.
- Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of EMNLP-IJCNLP*, 3982-3992.
- Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. *The Annals of Mathematical Statistics*, 41(5), 1397-1409.
- Roberts, S. W. (1966). A comparison of some control chart procedures. *Technometrics*, 8(3), 411-430.
- Robertson, S., and Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333-389.
- Shin, J., Ramdas, A., and Rinaldo, A. (2022). E-detectors: A nonparametric framework for sequential change detection. *arXiv:2203.03532*.
- Szigriszt Pazos, F. (1993). *Sistemas predictivos de legibilidad del mensaje escrito: fórmula de perspicuidad*. Doctoral thesis, Universidad Complutense de Madrid.
- Tian, K., Mitchell, E., Zhou, A., Sharma, A., Rafailov, R., Yao, H., Finn, C., and Manning, C. D. (2023). Just ask for calibration: Strategies for eliciting calibrated confidence scores from language models fine-tuned with human feedback. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*.
- Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Kong, L., Liu, Q., Liu, T., and Sui, Z. (2024). Large language models are not fair evaluators. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. (2023). Self-consistency improves chain of thought reasoning in language models. *International Conference on Learning Representations*.
- Xiong, M., Hu, Z., Lu, X., Li, Y., Fu, J., He, J., and Hooi, B. (2024). Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. *International Conference on Learning Representations*.
- Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694-699.
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., and Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems*, 36.
