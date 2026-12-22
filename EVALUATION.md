# Milestone 3 evaluation

22 December 2026 · Five NVIDIA requests · One local abstention

All five requests to `nvidia/nemotron-3.5-super-vl-120b-a12b` returned HTTP 200 and parsed under the requested strict JSON schema. Before each send, the check compared the serialized question and every numbered topic and summary with the local retrieval results. No retries or discovery requests were used.

Elapsed time includes search on a loaded index, client setup, generation and validation. It excludes Streamlit rendering. The local case measures search and the empty-input guard. Each row is one observation. A pass requires a relevant answer with every claim supported by its own citation, or abstention for an unrelated question. Counts reflect manual review of the supplied summaries. All citation numbers were in range.

| Test question | Retrieved topics in rank order | Elapsed | Supported citations | Groundedness and relevance | Result |
| --- | --- | ---: | ---: | --- | --- |
| I have an imbalanced binary classification dataset. Which algorithms and metrics should I consider? | Logistic regression, Balanced accuracy, Class imbalance | 4.208 s | 4/4 | Relevant baseline, weighting conditions and metric interpretation. Limited to one named algorithm. | Pass |
| Which regression algorithms should I consider for predicting house prices? | Linear regression, Regression metrics, Decision trees | 7.964 s | 8/8 | Both model families, caveats and error measures supported. | Pass |
| Should I normalize my features before using SVM? | Support vector machines, Feature scaling, Linear regression | 3.331 s | 4/5 | Scaling advice supported. Third result irrelevant. One rationale attributed model-specific behavior to a general scaling passage. | Fail |
| My classification model has high accuracy but low recall. What should I do? | Balanced accuracy, Accuracy, Recall | 3.917 s | 5/5 | Relevant diagnostic checks. Evidence supported evaluation advice only, with no demonstrated intervention to improve recall. | Pass |
| What is the capital of France? | None | 1.05 ms | N/A | Correct local abstention. The interface test separately verified the ML scope message and zero generation calls. | Pass |
| Should I normalize my features before using SVM? (retest) | Support vector machines, Feature scaling, Preprocessing pipeline | 3.296 s | 4/5 | Better third result. The same unsupported attribution recurred with a plural acronym. | Fail |

The final filter drops claims with uppercase acronyms absent from the cited topic and text, including plural variants. Mocked tests verified this change after the fifth request. No live result in this pilot reflects the final filter. The [later evaluation](evaluation/LIVE.md) includes a separate SVM retest. The filter can discard valid paraphrases and cannot establish semantic support. No generated answers or private configuration are included here.
