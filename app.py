import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import llm
from retrieval import Retriever

st.set_page_config(page_title="ML Model Selection Assistant", page_icon="🔎")
SECTIONS = {
    "algorithms": "Recommended algorithms",
    "reasons": "Reasons for selection",
    "metrics": "Recommended evaluation metrics",
    "preprocessing": "Preprocessing suggestions",
    "limitations": "Limitations and considerations",
}


@st.cache_resource
def load_retriever():
    return Retriever()


def get_api_key():
    load_dotenv(Path(__file__).with_name(".env"))
    key = os.getenv("NVIDIA_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("NVIDIA_API_KEY")
    except (FileNotFoundError, KeyError):
        return None


def show_answer(claims, results):
    st.header("AI-generated recommendations")
    for section, title in SECTIONS.items():
        items = [item for item in claims if item.section == section]
        if items:
            st.subheader(title)
            for item in items:
                st.text(f"{item.text} [{item.source}]")
    st.info("Final model selection requires empirical evaluation on your own data.")
    st.subheader("Source citations")
    for number in sorted({item.source for item in claims}):
        passage = results[number - 1]
        st.markdown(f"[{number}] [{passage['topic']}]({passage['url']})")


st.title("ML Model Selection Assistant")
st.write("Search short summaries of the scikit-learn guides for models, metrics and preprocessing.")

with st.form("search"):
    question = st.text_area(
        "Describe your machine learning problem",
        placeholder="I have an imbalanced fraud dataset. Which classification metrics should I use?",
        max_chars=2000,
    ).strip()
    st.caption("Search stays local. Generation sends your question and matched passages to NVIDIA. Omit private data.")
    search = st.form_submit_button("Find passages")
    generate = st.form_submit_button("Generate Recommendations", type="primary")

if search or generate:
    state = {"question": question, "results": [], "claims": [], "error": ""}
    st.session_state.search_result = state
    if question:
        state["results"] = load_retriever().search(question)
        if generate and state["results"]:
            with st.spinner("Generating recommendations with NVIDIA Nemotron…"):
                try:
                    state["claims"] = llm.generate(question, state["results"], get_api_key())
                    if not state["claims"]:
                        state["error"] = llm.INSUFFICIENT
                except llm.RecommendationError as error:
                    state["error"] = str(error)
                except Exception:
                    state["error"] = "Generation unavailable. Check your local secrets configuration."

state = st.session_state.get("search_result")
if state:
    results = state["results"]
    if not state["question"]:
        st.warning("Enter a question to start your search.")
    elif not results:
        st.info("No matching ML documentation. Ask about model selection, metrics or preprocessing.")
    else:
        if state["error"]:
            st.warning(state["error"])
        if state["claims"]:
            show_answer(state["claims"], results)
        with st.expander("Retrieved documentation", expanded=not state["claims"]):
            st.caption("Ranked by cosine similarity. Scores reflect shared wording, not model quality.")
            for rank, result in enumerate(results, 1):
                with st.container(border=True):
                    st.subheader(f"[{rank}] {result['topic']}")
                    st.write(result["text"])
                    st.markdown(f"[scikit-learn documentation]({result['url']}) · Similarity {result['score']:.3f}")

st.divider()
st.caption("Summaries based on documentation by the scikit-learn developers · BSD 3-Clause")
with st.expander("Source license"):
    st.text(Path(__file__).with_name("SCIKIT-LEARN-LICENSE.txt").read_text(encoding="utf-8"))
