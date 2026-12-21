import streamlit as st

from retrieval import Retriever

st.set_page_config(page_title="ML Model Selection Assistant", page_icon="🔎")


@st.cache_resource
def load_retriever():
    return Retriever()


st.title("ML Model Selection Assistant")
st.write("Search short summaries of the scikit-learn guides for models, metrics and preprocessing.")

with st.form("search"):
    question = st.text_area(
        "Describe your machine learning problem",
        placeholder="I have an imbalanced fraud dataset. Which classification metrics should I use?",
    )
    submitted = st.form_submit_button("Find passages", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question to start your search.")
    else:
        results = load_retriever().search(question)
        if not results:
            st.info("No matching terms. Try a model name or a term like classification or scaling.")
        else:
            st.caption("Ranked by cosine similarity. Scores reflect shared wording, not model quality.")
            for rank, result in enumerate(results, 1):
                with st.container(border=True):
                    st.subheader(f"{rank}. {result['topic']}")
                    st.write(result["text"])
                    st.markdown(f"[scikit-learn documentation]({result['url']}) · Similarity {result['score']:.3f}")

st.divider()
st.caption("Summaries based on documentation by the scikit-learn developers · BSD 3-Clause")
with st.expander("Source license"):
    from pathlib import Path

    st.text(Path(__file__).with_name("SCIKIT-LEARN-LICENSE.txt").read_text(encoding="utf-8"))
