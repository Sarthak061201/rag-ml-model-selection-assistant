import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import llm
from retrieval import Retriever

import app_ui as ui
from workspace import about, evaluation, knowledge_base

st.set_page_config(page_title="ModelLens", layout="wide", page_icon=str(ui.ROOT / "lens.svg"))

EXAMPLES = [
    ("Handling imbalanced classification", "balance",
     "I have an imbalanced binary classification dataset. Which algorithms and metrics should I consider?"),
    ("Predicting continuous house prices", "trending_up",
     "Which regression algorithms should I consider for predicting house prices?"),
    ("Choosing preprocessing for SVM", "tune", "Should I normalize my features before using SVM?"),
    ("Understanding high accuracy and low recall", "query_stats",
     "My classification model has high accuracy but low recall. What should I do?"),
]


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


def edit(question=""):
    st.session_state.draft = question
    st.session_state.problem = question
    st.session_state.pop("search_result", None)


def save_draft():
    st.session_state.draft = st.session_state.problem


def run_search(question, generate):
    state = {"question": question, "results": [], "claims": [], "error": ""}
    st.session_state.search_result = state
    if not question:
        return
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


def assistant():
    ui.heading("Model Assistant", "Describe your dataset and prediction task to explore "
               "suitable machine learning models.")
    st.session_state.setdefault("problem", st.session_state.get("draft", ""))
    with st.container(key="composer", gap=None):
        question = st.text_area(
            "Describe your machine learning problem", label_visibility="collapsed",
            placeholder="I have 5,000 customer records with an imbalanced binary target. "
                        "Which models should I evaluate?",
            max_chars=2000, height=146, key="problem", on_change=save_draft,
        ).strip()
        st.html(f'<div class="count">{len(st.session_state.problem):,} / 2,000</div>')
        with st.container(horizontal=True, key="actions", vertical_alignment="center"):
            st.button("Clear", type="tertiary", icon=":material/close:", on_click=edit, key="clear")
            search = st.button("Find passages", icon=":material/search:", key="search")
            generate = st.button("Generate recommendations", type="primary", key="generate",
                                 icon=":material/arrow_forward:", icon_position="right")
    st.caption(":material/lock: Search stays local. Generation sends your question and matched "
               "passages to NVIDIA. Omit private data.")
    if search or generate:
        run_search(question, generate)
    state = st.session_state.get("search_result")
    if not state or state["question"] != question:
        with st.container(key="examples", gap=None):
            st.html('<h2 class="section">Try an example</h2>')
            for i, (label, icon, prompt) in enumerate(EXAMPLES):
                st.button(label, icon=f":material/{icon}:", type="tertiary", width="stretch",
                          key=f"example_{i}", on_click=edit, args=(prompt,))
    elif not question:
        st.warning("Enter a question to start your search.")
    elif not state["results"]:
        st.info("No matching ML documentation. Ask about model selection, metrics or preprocessing.")
    elif state["claims"]:
        with st.container(key="analysis"):
            left, right = st.columns([1.55, 1], gap="large")
            with left:
                ui.recommendations(state["claims"], state["results"])
            with right:
                ui.evidence(state["results"])
    else:
        if state["error"]:
            st.warning(state["error"])
        ui.evidence(state["results"])


ui.style()
page = ui.navigation()
if page == "Assistant":
    assistant()
elif page == "Knowledge Base":
    knowledge_base(load_retriever().passages)
elif page == "Evaluation":
    evaluation()
else:
    about()
