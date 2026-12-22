"""Shared presentation for ModelLens. Only local assets supply markup and CSS."""
from html import escape
from pathlib import Path

import streamlit as st

import llm

ROOT = Path(__file__).parent
REPO = "https://github.com/Sarthak061201/rag-ml-model-selection-assistant"
PAGES = {"Assistant": "chat_bubble_outline", "Knowledge Base": "menu_book",
         "Evaluation": "bar_chart", "About": "info"}
SECTIONS = {"algorithms": "Recommended algorithms", "reasons": "Selection rationale",
            "metrics": "Evaluation metrics", "preprocessing": "Preprocessing",
            "limitations": "Limitations"}


def style():
    st.html(ROOT / "style.css")


def navigate(name):
    st.session_state.page = name


def navigation(development):
    active = st.session_state.setdefault("page", "Assistant")
    with st.sidebar:
        st.html('<div class="brand"><span class="lens" aria-hidden="true"></span>ModelLens</div>')
        with st.container(key="navigation", gap=None):
            for name, icon in PAGES.items():
                st.button(name, key="nav_" + name, icon=f":material/{icon}:",
                          type="primary" if name == active else "tertiary",
                          width="stretch", on_click=navigate, args=(name,))
        with st.container(key="footer", gap="small"):
            mode = "Private Development Mode" if development else "Public Demo Mode"
            engine = llm.MODEL if development else "Local TF-IDF search"
            st.html(f'<div class="model">{mode}<code>{escape(engine)}</code></div>')
            st.markdown(f"[:material/open_in_new: GitHub repository]({REPO})")
    return active


def heading(title, subtitle):
    st.html(f'<header class="page"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>')


def recommendations(claims, results, *, demo):
    title = "Prewritten demo recommendations" if demo else "Recommendations"
    st.html(f'<h2 class="section">{title}</h2>')
    for section, title in SECTIONS.items():
        items = [item for item in claims if item.section == section]
        if not items:
            continue
        st.html(f'<h3 class="report">{title}</h3>')
        for item in items:
            # Treat model text strictly as text, including Markdown and HTML syntax.
            body = escape(item.text)
            topic = escape(results[item.source - 1]["topic"])
            if section == "algorithms" and body.lower().startswith(topic.lower()):
                body = f"<strong>{body[:len(topic)]}</strong>" + body[len(topic):]
            st.html(f'<p class="claim">{body}&nbsp;<a href="#source-{item.source}" '
                    f'aria-label="Evidence {item.source}, {topic}">[{item.source}]</a></p>')
    st.caption("Validate the suggested models on your own dataset before choosing one.")


def evidence(results):
    st.html('<h2 class="section">Retrieved evidence</h2>')
    st.caption("Cosine similarity measures wording overlap with your question. "
               "It does not measure model confidence or accuracy.")
    for rank, result in enumerate(results, 1):
        score = result["score"]
        with st.container(key=f"source_{rank}", gap="small"):
            st.subheader(f"[{rank}] {result['topic']}", anchor=f"source-{rank}")
            st.html(f'<div class="score"><div aria-hidden="true"><i style="width:{score:.3%}">'
                    f'</i></div>{score:.3f}</div>')
            with st.expander("View passage"):
                st.text(result["text"])
                st.markdown(f"[{rank}] [scikit-learn documentation ↗]({result['url']})")


def license_info():
    st.caption("Summaries based on the scikit-learn user guide · BSD 3-Clause")
    with st.expander("Source license"):
        st.text((ROOT / "SCIKIT-LEARN-LICENSE.txt").read_text(encoding="utf8"))
