# ML Model Selection Assistant

Search 18 short, cited summaries of scikit-learn documentation for help choosing a model, preprocessing steps, or evaluation metrics.

Try **Which metrics suit an imbalanced classification dataset?** The app returns Balanced accuracy, Class imbalance, and Accuracy, with a link to each source.

## Run locally on Windows

Open PowerShell in the project folder. The current release was tested with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Enter a question and select **Find passages**. Search runs locally without an API key.

## How search works

The retriever combines each passage's topic, keywords, and text from [the knowledge base](data/passages.json). It builds a TF-IDF index of single words and word pairs, then ranks passages by cosine similarity to the question. Streamlit caches the index across searches.

Each query returns up to three positive-scoring passages. Similarity measures overlap in wording. A high score does not predict how well an algorithm will perform on your data. If a query has no matches, try a specific term such as “recall” or “feature scaling.”

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The four tests cover ranking, source links, empty results, and Streamlit interactions. The expected topic appeared in the top three for all eight example questions in [the test suite](tests/test_app.py). These examples are regression checks. A separate evaluation set would be needed to estimate performance on new questions.

## Project status

Milestone 1 implements retrieval. The next milestone will use retrieved passages to generate recommendations with citations.

## Attribution

The summaries draw on the [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html) by the scikit-learn developers. Each passage links to its source. See the [BSD 3-Clause license](SCIKIT-LEARN-LICENSE.txt).
