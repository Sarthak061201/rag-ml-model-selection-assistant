import streamlit as st

import llm
from retrieval import Retriever
from settings import development_enabled, setting

import app_ui as ui
from workspace import about, evaluation, knowledge_base

st.set_page_config(page_title="ModelLens", layout="wide", page_icon=str(ui.ROOT / "lens.svg"))
DEVELOPMENT = development_enabled()
MAX_LENGTH = 2000

EXAMPLES = [
    ("Handling imbalanced classification", "balance",
     "I have an imbalanced binary classification dataset. Which algorithms and metrics should I consider?"),
    ("Predicting continuous house prices", "trending_up",
     "Which regression algorithms should I consider for predicting house prices?"),
    ("Choosing preprocessing for SVM", "tune", "Should I normalize my features before using SVM?"),
    ("Understanding high accuracy and low recall", "query_stats",
     "My classification model has high accuracy but low recall. What should I do?"),
]

# Original examples keyed by prompt. Resolve citations against today's ranking.
DEMOS = {
    EXAMPLES[0][2]: [
        ("algorithms", "Logistic regression", "Logistic regression is a useful starting point if a linear boundary looks plausible."),
        ("reasons", "Class imbalance", "Try balanced class weights if the classifier supports them. This gives rare labels more influence."),
        ("metrics", "Balanced accuracy", "Compare balanced accuracy so each class contributes equally, even when one is rare."),
    ],
    EXAMPLES[1][2]: [
        ("algorithms", "Linear regression", "Linear regression offers a baseline if prices change roughly linearly with the features."),
        ("algorithms", "Decision trees", "Decision trees can predict prices with threshold rules. Keep the tree shallow for easier inspection."),
        ("metrics", "Regression metrics", "Report mean absolute error in the same currency as the prices. Compare both models on the same held-out homes."),
    ],
    EXAMPLES[2][2]: [
        ("preprocessing", "Support vector machines", "Scale the features before fitting an SVM and tune C on validation data."),
        ("preprocessing", "Feature scaling", "StandardScaler can bring features to unit variance. Leave centering off for sparse inputs."),
        ("limitations", "Preprocessing pipeline", "Fit the scaler inside a pipeline so each fold learns its transformation only from training rows."),
    ],
    EXAMPLES[3][2]: [
        ("reasons", "Accuracy", "A large majority class can hide missed minority cases. Inspect scores for each class."),
        ("metrics", "Recall", "Check what fraction of actual positives you detect. Read recall alongside precision."),
        ("metrics", "Balanced accuracy", "Average recall across classes with balanced accuracy to give each class equal weight."),
    ],
}


@st.cache_resource
def load_retriever():
    return Retriever()


def get_api_key():
    key = setting("NVIDIA_API_KEY")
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


def show_example(prompt):
    edit(prompt)
    if not DEVELOPMENT:
        run_search(prompt)


def run_search(question, generate=False):
    state = {"question": question, "results": [], "claims": [], "error": "", "development": DEVELOPMENT}
    st.session_state.search_result = state
    if not question or len(question) > MAX_LENGTH:
        return
    state["results"] = load_retriever().search(question)
    if not DEVELOPMENT:
        ranks = {p["topic"]: i for i, p in enumerate(state["results"], 1)}
        state["claims"] = [
            llm.Claim(section=section, text=text, source=ranks[topic])
            for section, topic, text in DEMOS.get(question, ()) if topic in ranks
        ]
    elif generate and state["results"]:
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
            max_chars=MAX_LENGTH, height=146, key="problem", on_change=save_draft,
        )
        st.html(f'<div class="count">{len(st.session_state.problem):,} / 2,000</div>')
        with st.container(horizontal=True, key="actions", vertical_alignment="center"):
            st.button("Clear", type="tertiary", icon=":material/close:", on_click=edit, key="clear")
            search = st.button("Find passages", icon=":material/search:", key="search",
                               type="secondary" if DEVELOPMENT else "primary")
            generate = DEVELOPMENT and st.button(
                "Generate recommendations", type="primary", key="generate",
                icon=":material/arrow_forward:", icon_position="right",
            )
    if DEVELOPMENT:
        st.caption(":material/lock: Generation sends your question and matched passages to NVIDIA. Omit private data.")
    else:
        st.caption(":material/lock: Public demo · Search runs on this server. Examples are prewritten. No LLM calls.")
    if len(question) > MAX_LENGTH:
        st.warning("Keep your question within 2,000 characters.")
        return
    question = question.strip()
    if search or generate:
        run_search(question, generate)
    state = st.session_state.get("search_result")
    if not state or state.get("development") != DEVELOPMENT or state["question"] != question:
        with st.container(key="examples", gap=None):
            title = "Try an example" if DEVELOPMENT else "Explore a recommendation example"
            st.html(f'<h2 class="section">{title}</h2>')
            for i, (label, icon, prompt) in enumerate(EXAMPLES):
                st.button(label, icon=f":material/{icon}:", type="tertiary", width="stretch",
                          key=f"example_{i}", on_click=show_example, args=(prompt,))
    elif not question:
        st.warning("Enter a question to start your search.")
    elif not state["results"]:
        st.info("No matching ML documentation. Ask about model selection, metrics or preprocessing.")
    elif state["claims"]:
        with st.container(key="analysis"):
            left, right = st.columns([1.55, 1], gap="large")
            with left:
                ui.recommendations(state["claims"], state["results"], demo=not DEVELOPMENT)
            with right:
                ui.evidence(state["results"])
    else:
        if state["error"]:
            st.warning(state["error"])
        ui.evidence(state["results"])


ui.style()
page = ui.navigation(DEVELOPMENT)
if page == "Assistant":
    assistant()
elif page == "Knowledge Base":
    knowledge_base(load_retriever().passages)
elif page == "Evaluation":
    evaluation()
else:
    about()
