"""Local documentation, experiment report and project information."""
from dataclasses import dataclass
from html import escape

import streamlit as st

from app_ui import REPO, ROOT, heading, license_info
from evaluation.dashboard import benchmark

GROUPS = {
    "Algorithms": {"Logistic regression", "Linear regression", "Decision trees", "Random forest",
                   "Support vector machines", "K-nearest neighbors"},
    "Metrics": {"Accuracy", "Balanced accuracy", "Precision", "Recall", "F1-score", "Regression metrics"},
    "Preprocessing": {"Feature scaling", "Categorical features", "Preprocessing pipeline"},
    "Validation & imbalance": {"Class imbalance", "Cross-validation", "Stratified cross-validation"},
}


def reset_filters():
    st.session_state.update(query="", category="All topics")


def knowledge_base(passages):
    heading("Knowledge Base", "Browse the scikit-learn summaries used to ground recommendations.")
    with st.container(horizontal=True, vertical_alignment="bottom", key="filters"):
        term = st.text_input("Search documentation", key="query", placeholder="Search by keyword",
                             max_chars=200, icon=":material/search:").strip().casefold()
        category = st.selectbox("Category", ["All topics", *GROUPS], key="category")
        st.button("Reset", key="reset_filters", on_click=reset_filters, icon=":material/restart_alt:")
    matches = [p for p in passages if
               (category == "All topics" or p["topic"] in GROUPS[category])
               and term in " ".join(p[k] for k in ("topic", "keywords", "text")).casefold()]
    st.caption(f"{len(matches)} of {len(passages)} passages")
    with st.container(key="library", gap=None):
        for entry in matches:
            with st.expander(entry["topic"]):
                st.text(entry["text"])
                st.markdown(f"[scikit-learn documentation ↗]({entry['url']})")
    if not matches:
        st.info("No passages match. Try another term or reset your filters.")
    license_info()


@dataclass
class Trial:
    question: str
    topics: str
    elapsed: str
    support: str
    notes: str
    result: str


def read_trials():
    report = (ROOT / "EVALUATION.md").read_text(encoding="utf8")
    return [Trial(*(cell.strip() for cell in line.strip("|").split("|")))
            for line in report.splitlines() if line.startswith("| ")][2:]


def latency_chart(hosted):
    labels = ["Class imbalance", "House prices", "SVM scaling", "Accuracy vs. recall", "SVM scaling · retest"]
    maximum = max(float(t.elapsed.split()[0]) for t in hosted)
    bars = ""
    for label, trial in zip(labels, hosted, strict=True):
        width = 100 * float(trial.elapsed.split()[0]) / maximum
        bars += (f'<div class="bar"><span>{label}</span><div><i style="width:{width}%"></i></div>'
                 f'<code>{escape(trial.elapsed)}</code></div>')
    st.html(f'<div class="chart"><h2 class="section">Hosted response latency</h2>{bars}</div>')


def evaluation():
    heading("Evaluation", "Retrieval quality, response times and citation review.")
    benchmark(ROOT / "evaluation")
    with st.expander("Milestone 3 · Preliminary live evaluation"):
        try:
            pilot()
        except (OSError, ValueError, StopIteration, ZeroDivisionError):
            st.info("The original pilot report is unavailable.")


def pilot():
    trials = read_trials()
    original = [t for t in trials if "(retest)" not in t.question]
    hosted = [t for t in trials if t.elapsed.endswith(" s")]
    local = next(t for t in trials if t.elapsed.endswith(" ms"))
    passed = sum(t.result == "Pass" for t in original)
    supported, total = map(sum, zip(*(map(int, t.support.split("/")) for t in hosted)))
    stats = [("Distinct questions", len(original)), ("Passed", passed),
             ("Failed", len(original) - passed), ("Live requests", len(hosted)),
             ("Claims supported", f"{supported}/{total}")]
    st.html('<div class="stats">' + "".join(
        f'<div>{name}<strong>{value}</strong></div>' for name, value in stats) + '</div>')
    st.caption("Pass and fail counts cover the original questions. Request and claim totals include the SVM retest.")
    latency_chart(hosted)
    st.caption("Seconds from retrieval through validation, excluding rendering. One observation per run.")
    st.write(f"**Local rejection** · {local.elapsed} · No NVIDIA request")
    st.html('<h2 class="section">Run details</h2>')
    rows = ""
    for t in trials:
        status = "pass" if t.result == "Pass" else "fail"
        rows += (f'<tr><td><details><summary>{escape(t.question)}</summary>'
                 f'{escape(t.topics)}<br>{escape(t.notes)}</details></td>'
                 f'<td>{escape(t.elapsed)}</td><td>{escape(t.support)}</td>'
                 f'<td class="{status}">{escape(t.result)}</td></tr>')
    st.html('<table class="runs"><thead><tr><th>Question</th><th>Time</th>'
            '<th>Supported</th><th>Result</th></tr></thead><tbody>' + rows + '</tbody></table>')
    st.warning("Both SVM runs attributed a model-specific claim to a general scaling passage. "
               "The later benchmark included one successful SVM retest. The acronym filter may discard valid "
               "paraphrases and cannot verify meaning.")


def about():
    heading("About ModelLens", "A machine learning model selection assistant built on public scikit-learn documentation.")
    st.write("Explore candidate models, metrics and preprocessing steps, then check each recommendation "
             "against the passages that informed it.")
    st.write("Public Demo Mode runs local retrieval and pairs selected questions with prewritten "
             "examples. Only Private Development Mode enables live generation.")
    st.html('<h2 class="section">How private retrieval-augmented generation works</h2>')
    steps = ["User question", "TF-IDF retrieval", "Relevant documentation", "NVIDIA Nemotron",
             "Citation validation", "Recommendations"]
    st.html('<ol class="flow">' + "".join(f'<li>{step}</li>' for step in steps) + '</ol>')
    st.write("Python and Streamlit run the interface. Scikit-learn ranks local summaries by cosine "
             "similarity. On request, the OpenAI Python SDK sends the question and up to three passages "
             "to NVIDIA Nemotron. Pydantic checks the structured response before citation checks run.")
    st.html('<h2 class="section">Limitations</h2>')
    st.write("Lexical retrieval can miss synonyms or match unrelated text. The small corpus covers "
             "selected topics only. A valid reference can still misrepresent a source. Compare models "
             "on held-out data before making a decision.")
    st.markdown(f"[GitHub source ↗]({REPO}) · [Setup guide ↗]({REPO}#readme) · "
                "[scikit-learn documentation ↗](https://scikit-learn.org/stable/user_guide.html)")
    license_info()
