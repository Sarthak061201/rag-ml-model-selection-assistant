# ModelLens

Search 18 cited summaries of scikit-learn documentation or ask NVIDIA Nemotron to suggest models, metrics and preprocessing based on the retrieved evidence.

## Workspace

- **Assistant** keeps your draft and latest result while you navigate in the same Streamlit session. Pick an example to fill the editor without calling NVIDIA. Clear removes the draft and result. Follow a numbered citation to its matching evidence, then expand the passage to inspect the source. The similarity bar shows cosine similarity to the question, not prediction accuracy.
- **Knowledge Base** searches topic names, keywords and summaries. Combine a search with a category or use Reset to browse all passages.
- **Evaluation** loads the [Milestone 5 benchmark](evaluation/REPORT.md) and keeps the [Milestone 3 pilot](EVALUATION.md) separate. Both pilot SVM runs had a citation issue.
- **About** explains the retrieval pipeline, limitations, documentation and license.

Navigation, filters and evidence expansion never initiate generation. A full browser refresh starts a new Streamlit session. There is no persistent question history.

Try **Which metrics suit an imbalanced classification dataset?** Local search returns Balanced accuracy, Class imbalance and Accuracy. Use the linked sources to check recommendations before comparing models on your data.

## Run locally

From the project folder in PowerShell, create a virtual environment and install the dependencies. Tested with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). **Find passages** works locally without an API key. **Generate recommendations** sends your question and up to three matching summaries to NVIDIA. Leave out confidential information and personal data.

Run from the project root so Streamlit picks up the light theme in [.streamlit/config.toml](.streamlit/config.toml). [app_ui.py](app_ui.py) and [style.css](style.css) provide navigation and report styling. [workspace.py](workspace.py) contains the local reference pages. The interface uses system fonts and Streamlit's bundled Material icons. No frontend build step or separate server is required.

## Enable recommendations privately

1. Sign in to the [NVIDIA API Catalog](https://build.nvidia.com/) and follow the [API quickstart](https://docs.api.nvidia.com/nim/docs/api-quickstart) to generate a key with access to [Nemotron 3.5 Super VL](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-super-vl-120b-a12b).
2. If you do not already have a local configuration, run `Copy-Item .env.example .env` in the project directory.
3. Open **.env** in your local editor. Enter the key after `NVIDIA_API_KEY=`, save and restart Streamlit. Keep the tracked template empty. Never share your key in chat, screenshots or Git.
4. Alternatively, set the environment variable `NVIDIA_API_KEY` before starting the process or use a top-level Streamlit secret named `NVIDIA_API_KEY` in the secrets manager or local `.streamlit/secrets.toml`. Use one configuration method at a time. Git ignores both local secret files.

Free developer access is subject to [NVIDIA's terms and availability](https://docs.api.nvidia.com/nim/docs/product). Check your account for current limits before generating. Requests may be throttled. Wait before retrying a rate-limited request. Search remains available if access fails.

## How retrieval-augmented generation works

1. [retrieval.py](retrieval.py) indexes topics, keywords and text in [passages.json](data/passages.json) with TF-IDF unigrams and bigrams. Streamlit caches this index. Cosine similarity ranks up to three positive matches. Scores measure word overlap, so unrelated questions can still match. Blank or unmatched queries make no API call.
2. [llm.py](llm.py) labels the passages [1] through [3] and sends their topics and text alongside the question through the official OpenAI Python SDK. The only model is `nvidia/nemotron-3.5-super-vl-120b-a12b` at `https://integrate.api.nvidia.com/v1`. Each explicit generation uses at most one [chat completion](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-super-vl-120b-a12b-infer), with a 45-second SDK timeout, a 1,000-token output cap and no automatic retries.
3. The prompt requests only evidence-backed claims. An empty claim list signals insufficient evidence. Pydantic checks the response structure. The app rejects out-of-range citations and drops claims whose uppercase acronyms are absent from the cited topic and text. Check the linked passages for semantic support. See the [live evaluation](EVALUATION.md) for measured results and limitations.
4. [app.py](app.py) groups claims by section, links citation numbers to the original local source URLs, and keeps the latest result in session state across reruns. Expand **Retrieved documentation** to inspect the evidence. Final selection requires empirical evaluation on your dataset.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

[Retrieval and interface tests](tests/test_app.py) cover eight example questions, ranking, citations and empty states. [Generation tests](tests/test_llm.py) intercept SDK HTTP requests and simulate success, insufficient evidence, invalid output, missing credentials, network failures, rate limits and reruns. No live API key or credits are required.

[Workspace tests](tests/test_workspace.py) check example selection, clearing, navigation, citation links, escaped output, documentation filters and evaluation totals with mocked generation.

## Reproduce the benchmark

With the dependencies installed and the environment active, run the full offline comparison from the repository root.

```powershell
python -m evaluation.run_benchmark
```

No key, network connection or GPU is required. The runner validates [50 synthetic questions](evaluation/benchmark.json) with manually assigned passage titles, compares default unigram TF-IDF against the unchanged application retriever on the same titles and texts, then writes [ranked IDs](evaluation/results/retrieval_results.json), [aggregate metrics](evaluation/results/benchmark_summary.json) and a [report](evaluation/REPORT.md). The dashboard only reads saved results. Repeated runs should reproduce ranks with the same inputs and packages. Timings and run dates vary.

### Recorded v1.0 run · 22 December 2026

Binary relevance was macro-averaged across 40 answerable questions in six ML categories. Precision always divides by three, including missing slots. Hit@3 needs one relevant result. Recall@3 measures the fraction of labeled sources found for each question.

| Measure | Baseline | Current |
|---|---:|---:|
| Hit@1 | 57.50% | 75.00% |
| Hit@3 | 92.50% | 90.00% |
| Precision@3 | 38.33% | 39.17% |
| Recall@3 | 87.50% | 87.50% |
| MRR@3 | 0.7333 | 0.8250 |
| nDCG@3 | 0.7504 | 0.8289 |
| Mean / median / P95 (ms) | 0.3730 / 0.3510 / 0.5249 | 0.3958 / 0.3806 / 0.5451 |

The current configuration ranked a relevant passage first seven more times but found one fewer top-three hit. It rejected 5 of 10 unrelated prompts versus zero for baseline. It incorrectly rejected one answerable question about distance and units. Timing covers 20 warmed passes per system, excluding index construction and generation. These small corpus-specific samples measure retrieval only. Lexical collisions and sparse wording remain limitations.

### Optional generation review

Only after explicit approval, `python -m evaluation.run_benchmark --live` runs the [fixed sample and SVM regression check](evaluation/LIVE.md) once, with a 10-request ceiling including failures. Keep the private lock and review artifacts out of Git. After human review, `python -m evaluation.live` refreshes aggregate results offline. Valid citation IDs do not prove semantic support.

The approved Milestone 5 batch returned 10 schema-valid responses in 10 attempts with mean attempt time 1.915 s. All 20 citation IDs were in range. Preliminary assistant review found support for 18 of 20 claims, including six of six on the SVM check. Human review remains pending. Two unrelated questions were rejected by the model after passing retrieval. A third abstention reflected missing evidence for an answerable question.

### Suggested résumé bullets

- Built a reproducible TF-IDF benchmark with 50 manually labeled synthetic queries covering six ML categories and 10 unrelated prompts.
- Compared two retrieval configurations on 40 answerable questions, measuring 75.0% versus 57.5% Hit@1 and documenting a 2.5-point decline in Hit@3.
- Profiled 800 warmed searches per configuration and measured 0.545 ms P95 retrieval latency for the 18-passage ModelLens index on the benchmark machine.

## Attribution

The summaries draw on the [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html) by the scikit-learn developers. Each passage links to its source. See the [BSD 3-Clause license](SCIKIT-LEARN-LICENSE.txt).
