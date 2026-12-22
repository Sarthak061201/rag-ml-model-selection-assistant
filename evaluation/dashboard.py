"""Read saved artifacts only. No retriever or provider dependencies."""
from html import escape
import json

import streamlit as st

from .report import LIMITS, METHOD, comparison, failures, live_status


def bars(title, pairs, legends):
    rows = []
    for label, first, second in pairs:
        tracks = "".join(f'<div class="track"><i style="width:{value:.3%}"></i></div>'
                         f'<code>{value:.3f}</code>' for value in (first, second))
        rows.append(f'<div class="pair"><span>{escape(label)}</span>{tracks}</div>')
    st.html(f'<div class="chart"><h2 class="section">{title}</h2>'
            f'<div class="legend"><span>{legends[0]}</span><span>{legends[1]}</span></div>'
            + "".join(rows) + "</div>")


def benchmark(root):
    try:
        def read(name):
            return json.loads((root / name).read_text(encoding="utf8"))

        data = read("results/benchmark_summary.json")
        rows = read("benchmark.json")
        cases = failures(rows, read("results/retrieval_results.json"))
        meta = data["meta"]
        base, now = data["baseline"], data["current"]
        outside = meta["distribution"]["Out of scope"]
        total = sum(meta["distribution"].values())
        if total != len(rows):
            raise ValueError("Incomplete dataset")
        metrics = now["metrics"]
        stats = [("Questions", total), ("Answerable", total - outside), ("Out of scope", outside),
                 ("Hit Rate@3", f'{metrics["Hit@3"]:.1%}'), ("MRR@3", f'{metrics["MRR@3"]:.3f}'),
                 ("Mean search", f'{now["latency_ms"]["mean"]:.3f} ms')]
        st.caption(f'Milestone 5 · Benchmark v{meta["version"]} · {meta["date_utc"]} UTC')
        st.html('<div class="stats bench">' + "".join(
            f'<div>{name}<strong>{value}</strong></div>' for name, value in stats) + '</div>')
        with st.container(key="compare"):
            left, right = st.columns(2)
            with left:
                bars("Retrieval comparison", [(k, base["metrics"][k], v) for k, v in metrics.items()],
                     ("Baseline", "Current"))
            with right:
                bars("Current by category", [(k, v["Hit@3"], v["Recall@3"])
                                             for k, v in now["categories"].items()],
                     ("Hit@3", "Recall@3"))
        st.caption("Both charts use a 0–1 scale. Hit counts any relevant result. "
                   "Recall measures the share of relevant sources found.")
        st.html('<h2 class="section">Retrieval latency</h2>')
        table = comparison(data)
        st.table([dict(zip(("Statistic", "Baseline", "Current", "Change"), row))
                  for row in table[-3:]], hide_index=True)
        st.caption(f'{meta["repeats"]} warm passes over answerable questions. '
                   'Index creation and generation excluded.')
        st.html('<h2 class="section">Scope and retrieval failures</h2>')
        scope = now["scope"]
        st.write(f"**{scope['correct_rejection']:.1%}** correct rejection · "
                 f"**{scope['false_acceptance']:.1%}** false acceptance · "
                 f"**{scope['incorrect_rejection']:.1%}** incorrect rejection in scope")
        st.caption("The local gate rejects empty retrievals. These rates precede any generation.")
        for name, items in cases.items():
            with st.expander(f"{name} ({len(items)})"):
                for case in items:
                    st.text(case)
        with st.expander("Methodology, comparison and limitations"):
            st.markdown(METHOD)
            st.table([dict(zip(("Metric", "Baseline", "Current", "Change"), r))
                      for r in table[:-3]], hide_index=True)
            st.write(LIMITS)
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        st.info("Saved benchmark unavailable. Run python -m evaluation.run_benchmark locally.")
    st.html('<h2 class="section">Generation evaluation</h2>')
    try:
        st.write(live_status(root))
        with st.expander("Unsupported claims and abstention review"):
            path = root / "results/live_summary.json"
            stats = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
            if "assistant_supported" in stats:
                count = stats["assistant_supported_total"] - stats["assistant_supported"]
                st.write(f"Assistant assessment · {count} unsupported claims. See the "
                         "review notes in evaluation/LIVE.md for the evidence gaps.")
            if "unsupported" in stats:
                st.write(f'{stats["unsupported"]} unsupported among {stats["supported_reviewed"]} reviewed claims.')
            else:
                st.write("Human review pending. Valid identifiers alone cannot establish support.")
            st.write("Review each claim against its numbered passage. The SVM regression check "
                     "tests whether general scaling advice is misattributed to a specific model.")
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        st.info("Live summary unavailable.")
