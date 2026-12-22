# ML Model Selection Assistant

Search 18 cited summaries of scikit-learn documentation or ask NVIDIA Nemotron to suggest models, metrics and preprocessing based on the retrieved evidence.

Try **Which metrics suit an imbalanced classification dataset?** Local search returns Balanced accuracy, Class imbalance and Accuracy. Use the linked sources to check recommendations before comparing models on your data.

## Run locally

From the project folder in PowerShell, create a virtual environment and install the dependencies. Tested with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Find passages** works locally without an API key. **Generate Recommendations** sends your question and up to three matching summaries to NVIDIA. Leave out confidential information and personal data.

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

For an optional live check, configure a key, generate once with the example above and compare each numbered claim with the corresponding passage. This uses your NVIDIA account and checks model access and hosted response compatibility.

## Attribution

The summaries draw on the [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html) by the scikit-learn developers. Each passage links to its source. See the [BSD 3-Clause license](SCIKIT-LEARN-LICENSE.txt).
