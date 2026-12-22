# ModelLens

ModelLens helps students and practitioners choose a first model, metric or preprocessing step for a tabular ML problem. It searches 18 cited scikit-learn summaries and shows which passages support each example recommendation.

**Status** | Milestone 6 ready for manual deployment. Public Demo Mode runs without credentials. [Deployment guide](DEPLOYMENT.md) · [Benchmark report](evaluation/REPORT.md)

![ModelLens assistant with search and four example questions](docs/images/assistant.png)

## What problem does it solve?

A classifier can have high accuracy while missing nearly every rare case. Choosing a metric requires understanding which mistakes matter. ModelLens puts a short, relevant explanation next to its source so you can inspect the assumptions before comparing models on your data.

## Explore the application

- **Assistant** accepts up to 2,000 characters. Try *Which metrics suit an imbalanced classification dataset?* Select **Find passages** to see balanced accuracy, class imbalance and accuracy. Expand a passage for the summary and original documentation.
- **Public Demo Mode** runs TF-IDF search on the Streamlit server. Four fixed prompts have prewritten recommendations. Numbered citations follow the actual search ranking. Other questions return evidence only. No LLM requests are made.
- **Knowledge Base** filters summaries by keyword and category. **Evaluation** displays saved results, failure cases and a separate pilot. **About** explains the private pipeline and attribution.
- **Private Development Mode** adds an explicit generation button. Mode selection stays on the server. Providing a key alone cannot enable generation.

The draft and latest result stay in Streamlit session state. **Clear** removes both. The application writes no question history. Avoid personal or confidential data.

### Prewritten demonstration with live local retrieval

![Prewritten class imbalance example with numbered evidence](docs/images/recommendation-demo.png)

| Retrieved evidence | Knowledge Base |
|---|---|
| [![Expanded passage and cosine scores](docs/images/retrieved-evidence.png)](docs/images/retrieved-evidence.png) | [![Filtered documentation library](docs/images/knowledge-base.png)](docs/images/knowledge-base.png) |

<details>
<summary>Evaluation dashboard and mobile layout</summary>

![Saved retrieval comparison](docs/images/evaluation.png)

<img src="docs/images/mobile.png" alt="Assistant at a 390 pixel viewport" width="320">

</details>

## Architecture

Python and Streamlit serve the interface. Scikit-learn builds the index. The optional private pipeline uses the OpenAI Python SDK with NVIDIA's endpoint and Pydantic for structured responses.

```mermaid
flowchart TD
    A[Question] --> B[Validate length and trim whitespace]
    C[18 cited summaries] --> D[Cached TF-IDF index]
    B --> E[Cosine ranking]
    D --> E
    E -->|No positive score| F[No matching documentation]
    E -->|Top 1 to 3| G[Show passages, scores and links]
    G -->|Demo example only| H[Prewritten claims linked by topic]
    G -->|Development and explicit request| I[NVIDIA Nemotron]
    I --> J[Validate schema, citation range and acronyms]
    J --> K[Show supported references or a warning]
    L[Saved public reports] --> M[Evaluation dashboard]
```

### Retrieval methodology

The [baseline](evaluation/run_benchmark.py) uses default unigram TF-IDF on titles and text. The [application retriever](retrieval.py) adds curated keywords, removes common and conversational stop words, normalizes selected variants and indexes unigrams and bigrams. Both rank by cosine similarity, keep positive scores and break ties in corpus order. Scores measure lexical overlap. They cannot predict model accuracy or establish relevance.

## Benchmark results

The [50 curated synthetic questions](evaluation/benchmark.json) include 40 answerable questions across six ML categories and 10 out-of-scope questions. Each answerable question contributes equally. Hit Rate@3 counts questions with at least one relevant passage. Recall@3 measures the fraction of labeled passages recovered per question.

| Retrieval metric | Baseline | ModelLens |
|---|---:|---:|
| Hit Rate@1 | 57.5% | **75.0%** |
| Hit Rate@3 | 92.5% | 90.0% |
| Precision@3 | 38.33% | 39.17% |
| Recall@3 | 87.5% | 87.5% |
| MRR@3 | 0.7333 | 0.8250 |
| nDCG@3 | 0.7504 | 0.8289 |

ModelLens ranked a relevant passage first for 30 of 40 questions, up from 23. **Hit Rate@3 fell by 2.5 percentage points** (37 to 36 hits). The current retriever rejected five of ten unrelated prompts and missed one answerable question about distances and units entirely. The comparison changes multiple settings together.

See the [saved metrics and input hashes](evaluation/results/benchmark_summary.json), [per-question rankings](evaluation/results/retrieval_results.json) and [failure analysis](evaluation/REPORT.md).

## Install and run

Use Python 3.14 (tested on 3.14.2). From the repository root, create and activate an isolated environment.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux or macOS shells use this instead
# source .venv/bin/activate
```

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501). No GPU, key or configuration file is required. Missing or unrecognized mode values default to demo. See [DEPLOYMENT.md](DEPLOYMENT.md) for free Community Cloud hosting.

### Optional NVIDIA integration for private development

1. Check account access, terms and usage limits in the [NVIDIA API Catalog quickstart](https://docs.api.nvidia.com/nim/docs/api-quickstart). Hosted inference may consume credits.
2. Set `MODELLENS_MODE=development` and `NVIDIA_API_KEY` in your private process environment. Alternatively, copy [.env.example](.env.example) to a new ignored `.env`, change the mode and supply the key privately. Process variables take precedence. A top-level local Streamlit secret is also supported for the key.
3. Restart on localhost. Select **Generate recommendations** to send the question and up to three summaries to `nvidia/nemotron-3.5-super-vl-120b-a12b`. Never expose this mode on a public server. Anyone with app access could use the configured account.
4. Restore `MODELLENS_MODE=demo` and restart to disable generation.

Each generation uses one completion at most, a 45-second SDK timeout, a 1,000-token output cap and zero automatic retries. Empty retrievals stay local. Validation failures leave the evidence available. The [separate evaluation batch](evaluation/LIVE.md) has already run. Its private lock and review files must remain local.

## Tests and reproduction

With the environment active, run from the repository root.

```sh
python -m unittest discover -s tests -v
python -m evaluation.run_benchmark
```

The tests mock provider traffic. The offline benchmark rewrites the retrieval report, rankings and summary. Timing and dates can change. The dashboard reads saved files without running experiments.

## Repository layout

```text
app.py, app_ui.py, workspace.py      Streamlit pages and session state
settings.py, .env.example            Server mode and configuration template
style.css, lens.svg, .streamlit/     Theme and local assets
retrieval.py, llm.py                Search and private generation
data/passages.json                  Cited knowledge base
evaluation/                         Dataset, runners, dashboard and review notes
  results/                          Rankings and public aggregate metrics
tests/                              Offline unit and interface tests
docs/images/                        Six screenshots of the public demo
requirements.txt                    Pinned direct dependencies
EVALUATION.md, DEPLOYMENT.md         Pilot and hosting instructions
SCIKIT-LEARN-LICENSE.txt            Source attribution and terms
```

## Limitations and next steps

- This small, single-author benchmark is corpus-aware. Its scores measure retrieval on these questions only. Test vocabulary expansion and rejection thresholds on separate development data, then evaluate on independently labeled prompts.
- A valid citation can still misrepresent a source. Both [early SVM trials](EVALUATION.md) showed attribution errors. In a later [ten-request sample](evaluation/results/live_summary.json), all 20 citation IDs were valid, yet preliminary assistant review found two unsupported claims. Human review is pending. A successful SVM retest cannot establish a general fix.
- Expand coverage with reviewed passages and test claim-level grounding. Compare candidate models on held-out data before making a selection.

## Data sources and attribution

The [knowledge base](data/passages.json) summarizes the [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html) by the scikit-learn developers. Each passage includes its source URL. The [BSD 3-Clause notice](SCIKIT-LEARN-LICENSE.txt) applies to that material. The benchmark uses synthetic questions. No license has been assigned to the original ModelLens code.
