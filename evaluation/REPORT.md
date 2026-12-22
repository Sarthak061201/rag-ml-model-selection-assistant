# ModelLens retrieval benchmark · Milestone 5

Version 1.0 · 2026-12-22 UTC · Python 3.14.2
numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0, openai 2.54.0, pydantic 2.14.4, streamlit 1.68.0

## Method and sample

Each title uniquely identifies one of 18 summaries. Labels were assigned manually before
search. Both systems use the same titles, texts, cosine ordering, positive-score cutoff and
corpus-order tie breaking. Baseline uses default scikit-learn unigram TF-IDF including stop words.
Current uses the unchanged application retriever with keywords, custom stop words, normalization
and unigrams plus bigrams. This compares configurations as a whole.

Average each binary-relevance metric equally over the 40 answerable questions. Let G be the
gold set, h the number of distinct gold items in the top three, and r the first relevant rank.

- Hit@1 and Hit@3 are 1 if at least one gold item appears by that cutoff, otherwise 0.
- Precision@3 = h / 3. Empty slots count as misses. A single-label query can score at most 1/3.
- Recall@3 = h / |G|. A hit can still miss other relevant passages.
- MRR@3 averages 1/r for r up to 3 and zero on misses.
- nDCG@3 divides the sum of 1/log2(rank + 1) over relevant ranks by the same sum for
  ranks 1 through min(3, |G|). It rewards placing relevant results early.
- Correct rejection and false acceptance divide empty and nonempty results respectively by
  the 10 unrelated questions. Incorrect rejection divides empty in-scope results by 40.
  A nonempty irrelevant list is a retrieval miss, not a rejection. No LLM decisions enter these rates.
- Timing uses perf_counter, with one separate index build including corpus loading per system,
  then one untimed pass and alternating system order on repeated searches. Mean is total time
  divided by sample count, median is the middle value (midpoint for even counts), P95 is
  sorted observation ceil(0.95 × count). Times vary with hardware and load.

Classification (8) · Regression (7) · Evaluation metrics (8) · Preprocessing (7) · Cross-validation (5) · Class imbalance (5) · Out of scope (10)

Warm searches per system = 40 × 20. Single index builds took 1.804 ms baseline and 2.755 ms current.

## Comparison

Changes are current minus baseline. pp means percentage points.

| Metric | Baseline | Current | Change |
|---|---:|---:|---:|
| Hit@1 | 57.50% | 75.00% | +17.50 pp |
| Hit@3 | 92.50% | 90.00% | -2.50 pp |
| Precision@3 | 38.33% | 39.17% | +0.83 pp |
| Recall@3 | 87.50% | 87.50% | +0.00 pp |
| MRR@3 | 0.7333 | 0.8250 | +0.0917 |
| nDCG@3 | 0.7504 | 0.8289 | +0.0784 |
| Correct Rejection | 0.00% | 50.00% | +50.00 pp |
| False Acceptance | 100.00% | 50.00% | -50.00 pp |
| Incorrect Rejection | 0.00% | 2.50% | +2.50 pp |
| mean (ms) | 0.3730 | 0.3958 | +0.0228 ms |
| median (ms) | 0.3510 | 0.3806 | +0.0296 ms |
| p95 (ms) | 0.5249 | 0.5451 | +0.0202 ms |

## Category means

| Category | System | Hit@1 | Hit@3 | Precision@3 | Recall@3 | MRR@3 | nDCG@3 |
|---|---|---:|---:|---:|---:|---:|---:|
| Classification | baseline | 0.7500 | 1.0000 | 0.4167 | 1.0000 | 0.8542 | 0.8914 |
| Classification | current | 0.7500 | 1.0000 | 0.4167 | 1.0000 | 0.8750 | 0.9077 |
| Regression | baseline | 0.7143 | 0.8571 | 0.3810 | 0.8571 | 0.7619 | 0.7742 |
| Regression | current | 0.8571 | 1.0000 | 0.4286 | 1.0000 | 0.9286 | 0.9473 |
| Evaluation metrics | baseline | 0.5000 | 0.8750 | 0.3333 | 0.8125 | 0.6875 | 0.7061 |
| Evaluation metrics | current | 0.6250 | 0.7500 | 0.3333 | 0.7500 | 0.6875 | 0.7039 |
| Preprocessing | baseline | 0.4286 | 1.0000 | 0.4762 | 1.0000 | 0.6905 | 0.7704 |
| Preprocessing | current | 0.8571 | 0.8571 | 0.4286 | 0.8571 | 0.8571 | 0.8571 |
| Cross-validation | baseline | 0.6000 | 1.0000 | 0.3333 | 0.9000 | 0.8000 | 0.7750 |
| Cross-validation | current | 0.8000 | 1.0000 | 0.4000 | 1.0000 | 0.9000 | 0.9262 |
| Class imbalance | baseline | 0.4000 | 0.8000 | 0.3333 | 0.6000 | 0.5667 | 0.5101 |
| Class imbalance | current | 0.6000 | 0.8000 | 0.3333 | 0.6000 | 0.7000 | 0.6000 |

## Failure analysis

### Current · No relevant result (3)

- M01 · Of the messages flagged as junk, what fraction really are junk? — Returned Accuracy. Missing Precision
- M04 · How can I summarize the proportion of labels I got right overall? — Returned Stratified cross-validation, Balanced accuracy, Class imbalance. Missing Accuracy
- I03 · Can I give scarce training labels extra influence without duplicating rows? — Returned Preprocessing pipeline, K-nearest neighbors, Stratified cross-validation. Missing Class imbalance

### Current · Partial coverage (2)

- I04 · For a rare outcome, how can I adjust both training weights and validation splits? — Returned Preprocessing pipeline, Class imbalance, Cross-validation. Missing Stratified cross-validation
- I05 · What should I report for the minority class alongside a score averaging sensitivity and specificity? — Returned Balanced accuracy, F1-score, Class imbalance. Missing Recall

### Current · False acceptance (5)

- O04 · Who directed the movie Random Forest of Dreams? — Returned Random forest
- O07 · Write a SQL query to average sales by city. — Returned Categorical features, Linear regression, K-nearest neighbors
- O08 · Which train should I take from London to Oxford? — Returned Cross-validation
- O09 · How do I tune a guitar for a live performance? — Returned Support vector machines
- O10 · What is the best way to split a restaurant bill equally? — Returned F1-score, Stratified cross-validation, Cross-validation

### Current · Incorrect rejection (1)

- P03 · Why would income in dollars dominate distances compared with age in years? — Returned nothing. Missing Feature scaling

### Baseline · No relevant result (3)

- R01 · Sales climb roughly in a straight line with advertising spend. Where do I start? — Returned Support vector machines, Class imbalance, Stratified cross-validation. Missing Linear regression
- M04 · How can I summarize the proportion of labels I got right overall? — Returned Linear regression, Stratified cross-validation, F1-score. Missing Accuracy
- I03 · Can I give scarce training labels extra influence without duplicating rows? — Returned K-nearest neighbors, Preprocessing pipeline, Stratified cross-validation. Missing Class imbalance

### Baseline · Partial coverage (4)

- M07 · How do I track both bogus alerts and missed events separately? — Returned Balanced accuracy, Precision, Preprocessing pipeline. Missing Recall
- V04 · I transformed the entire dataset before splitting. How do I avoid leakage during evaluation? — Returned Cross-validation, Regression metrics, Precision. Missing Preprocessing pipeline
- I04 · For a rare outcome, how can I adjust both training weights and validation splits? — Returned Preprocessing pipeline, Cross-validation, Class imbalance. Missing Stratified cross-validation
- I05 · What should I report for the minority class alongside a score averaging sensitivity and specificity? — Returned Balanced accuracy, F1-score, Class imbalance. Missing Recall

### Baseline · False acceptance (10)

- O01 · Which ocean surrounds the Maldives? — Returned Class imbalance, F1-score, Linear regression
- O02 · How long should sourdough ferment overnight? — Returned Precision
- O03 · How is a cricket team's net run rate calculated? — Returned Precision, Logistic regression, Linear regression
- O04 · Who directed the movie Random Forest of Dreams? — Returned Random forest, F1-score, Class imbalance
- O05 · How many moons orbit Mars? — Returned Precision, Random forest, Support vector machines
- O06 · How do I center a div with CSS flexbox? — Returned Support vector machines, Precision, Stratified cross-validation
- O07 · Write a SQL query to average sales by city. — Returned K-nearest neighbors, Categorical features, Decision trees
- O08 · Which train should I take from London to Oxford? — Returned Cross-validation, Feature scaling, Decision trees
- O09 · How do I tune a guitar for a live performance? — Returned Precision, Support vector machines, Logistic regression
- O10 · What is the best way to split a restaurant bill equally? — Returned F1-score, Linear regression, Logistic regression

### Baseline · Incorrect rejection (0)


## Generation

API success 100.0% · Mean attempt 1.915 s

API successes 10/10 · Valid JSON responses 10 · Valid citation IDs 20/20

Local rejections 0 · Model abstentions 3 · Empty after filtering 0 · Errors 0

Answers to unrelated questions 0 · In-scope model abstentions 1

**Assistant assessment · preliminary**

Grounded claims · 18/20

Relevant answers · 6/7

Appropriate abstentions · 3/3

SVM claims grounded · 6/6

Unsupported claims · 2

**Human review**

Claims grounded · no judgments · 20 pending review

Answers relevant · no judgments · 7 pending review

Appropriate abstentions · no judgments · 3 pending review

SVM check · 0/6 claims reviewed

The [Milestone 3 pilot](../EVALUATION.md) is separate. Its SVM citation issue motivated the additional regression prompt. See the [sample and review rubric](LIVE.md).

## Limitations and next steps

The questions are synthetic and judged by one author. Labels reflect direct support in
short summaries and may omit plausible alternatives. This small, corpus-aware sample cannot
establish generalization, model accuracy or answer quality. Topic collisions can admit unrelated
requests and paraphrases may miss lexical matches. Test scope thresholds, vocabulary expansion
and reranking on separate development data, then validate on a fresh independently labeled set.

Run `python -m evaluation.run_benchmark` from the repository root. Input SHA-256 hashes and package versions are in [the summary](results/benchmark_summary.json).
