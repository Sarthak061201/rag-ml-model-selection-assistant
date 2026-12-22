"""Render only benchmark metadata and allowlisted live aggregates."""
import json
from pathlib import Path

from .metrics import NAMES

ROOT = Path(__file__).parent
METHOD = """Each title uniquely identifies one of 18 summaries. Labels were assigned manually before
search. Both systems use the same titles, texts, cosine ordering, positive-score cutoff and
corpus-order tie breaking. Baseline uses default scikit-learn unigram TF-IDF including stop words.
Current uses the unchanged application retriever with keywords, custom stop words, normalization
and unigrams plus bigrams. This compares configurations as a whole.

Average each binary-relevance metric equally over the 40 answerable questions. Let G be the
gold set, h the number of distinct gold items in the top three, and r the first relevant rank.

- Hit@1 and Hit@3 are 1 if at least one gold item appears by that cutoff, otherwise 0.
- Precision@3 = h / 3. Empty slots count as misses. A single-label query can score at most 1/3.
- Recall@3 = h / |G|. A hit can still miss other relevant passages.
- MRR@3 averages 1/r for r up to 3 and zero on misses.
- nDCG@3 divides the sum of 1/log2(rank + 1) over relevant ranks by the same sum for
  ranks 1 through min(3, |G|). It rewards placing relevant results early.
- Correct rejection and false acceptance divide empty and nonempty results respectively by
  the 10 unrelated questions. Incorrect rejection divides empty in-scope results by 40.
  A nonempty irrelevant list is a retrieval miss, not a rejection. No LLM decisions enter these rates.
- Timing uses perf_counter, with one separate index build including corpus loading per system,
  then one untimed pass and alternating system order on repeated searches. Mean is total time
  divided by sample count, median is the middle value (midpoint for even counts), P95 is
  sorted observation ceil(0.95 × count). Times vary with hardware and load."""

LIMITS = """The questions are synthetic and judged by one author. Labels reflect direct support in
short summaries and may omit plausible alternatives. This small, corpus-aware sample cannot
establish generalization, model accuracy or answer quality. Topic collisions can admit unrelated
requests and paraphrases may miss lexical matches. Test scope thresholds, vocabulary expansion
and reranking on separate development data, then validate on a fresh independently labeled set."""


def failures(rows, details, system="current"):
    by_id = {d["id"]: d[system] for d in details}
    groups = {key: [] for key in ("No relevant result", "Partial coverage", "False acceptance",
                                  "Incorrect rejection")}
    for q in rows:
        ranked = by_id[q["id"]]
        gold = set(q["relevant"])
        missing = sorted(gold.difference(ranked))
        if not gold and ranked:
            reason = "False acceptance"
        elif gold and not ranked:
            reason = "Incorrect rejection"
        elif gold and len(missing) == len(gold):
            reason = "No relevant result"
        elif missing:
            reason = "Partial coverage"
        else:
            continue
        label = q["id"] + " · " + q["question"]
        groups[reason].append(label + " — Returned " + (", ".join(ranked) or "nothing")
                              + (". Missing " + ", ".join(missing) if missing else ""))
    return groups


def comparison(summary):
    rows = []
    for group in ("metrics", "scope", "latency_ms"):
        for key, delta in summary["delta"][group].items():
            a, b = (summary[name][group][key] for name in ("baseline", "current"))
            if group == "latency_ms":
                rows.append((key + " (ms)", f"{a:.4f}", f"{b:.4f}", f"{delta:+.4f} ms"))
            elif key in ("MRR@3", "nDCG@3"):
                rows.append((key, f"{a:.4f}", f"{b:.4f}", f"{delta:+.4f}"))
            else:
                rows.append((key.replace("_", " ").title() if group == "scope" else key,
                             f"{a:.2%}", f"{b:.2%}", f"{delta*100:+.2f} pp"))
    return rows


def live_status(root=ROOT):
    path = root / "results/live_summary.json"
    if not path.exists():
        return "Pending · No Milestone 5 live measurements saved."
    data = json.loads(path.read_text(encoding="utf8"))
    def number(key):
        value = data[key]
        if type(value) not in (int, float):
            raise ValueError("Invalid live count")
        return value

    lines = [f"API successes {number('api_successes')}/{number('requests')} · "
             f"Valid JSON responses {number('valid_json_responses')} · "
             f"Valid citation IDs {number('valid_ids')}/{number('citation_ids')}",
             f"Local rejections {number('local_rejections')} · Model abstentions {number('llm_abstentions')} · "
             f"Empty after filtering {number('filtered_empty')} · Errors {number('validation_or_api_errors')}",
             f"Answers to unrelated questions {number('answers_to_unrelated')} · "
             f"In-scope model abstentions {number('in_scope_abstentions')}"]
    if data["requests"]:
        lines.insert(0, f"API success {number('api_success_percent')}% · "
                     f"Mean attempt {number('mean_seconds'):.3f} s")
    if "assistant_supported" in data:
        lines.append("**Assistant assessment · preliminary**")
        for key, label in (("supported", "Grounded claims"), ("relevant", "Relevant answers"),
                           ("appropriate", "Appropriate abstentions"), ("svm_supported", "SVM claims grounded")):
            field = "assistant_" + key
            if field in data:
                lines.append(f"{label} · {number(field)}/{number(field + '_total')}")
        lines.append(f"Unsupported claims · {number('assistant_supported_total') - number('assistant_supported')}")
    lines.append("**Human review**")
    for key, label in (("supported", "Claims grounded"), ("relevant", "Answers relevant"),
                       ("appropriate_abstentions", "Appropriate abstentions")):
        result = (f"{number(key)}/{number(key + '_reviewed')} reviewed"
                  if key in data else "no judgments")
        lines.append(f"{label} · {result} · {number(key + '_pending')} pending review")
    lines.append(f"SVM check · {number('svm_reviewed')}/{number('svm_claims')} claims reviewed")
    for key in ("unsupported", "svm_unsupported"):
        if key in data:
            lines.append(f"{key.replace('_', ' ')} · {number(key)}")
    return "\n\n".join(lines)


def publish(rows, summary, details, root=ROOT):
    m = summary["meta"]
    a, b = summary["baseline"], summary["current"]
    lines = ["# ModelLens retrieval benchmark · Milestone 5", "",
             f"Version {m['version']} · {m['date_utc']} UTC · Python {m['python']}",
             ", ".join(f"{k} {v}" for k, v in m["packages"].items()), "",
             "## Method and sample", "", METHOD, "",
             " · ".join(f"{c} ({n})" for c, n in m["distribution"].items()), "",
             f"Warm searches per system = 40 × {m['repeats']}. Single index builds took "
             f"{a['build_ms']:.3f} ms baseline and {b['build_ms']:.3f} ms current.", "",
             "## Comparison", "", "Changes are current minus baseline. pp means percentage points.",
             "", "| Metric | Baseline | Current | Change |", "|---|---:|---:|---:|"]
    lines.extend("| " + " | ".join(row) + " |" for row in comparison(summary))
    lines += ["", "## Category means", "", "| Category | System | " + " | ".join(NAMES) + " |",
              "|---|---|" + "---:|" * len(NAMES)]
    for cat in b["categories"]:
        for name in ("baseline", "current"):
            values = summary[name]["categories"][cat]
            lines.append(f"| {cat} | {name} | " + " | ".join(f"{values[k]:.4f}" for k in NAMES) + " |")
    lines += ["", "## Failure analysis", ""]
    for name in ("current", "baseline"):
        for reason, cases in failures(rows, details, name).items():
            lines += [f"### {name.title()} · {reason} ({len(cases)})", ""]
            lines.extend("- " + case for case in cases)
            lines.append("")
    lines += ["## Generation", "", live_status(root), "",
              "The [Milestone 3 pilot](../EVALUATION.md) is separate. Its SVM citation issue "
              "motivated the additional regression prompt. See the [sample and review rubric](LIVE.md).",
              "", "## Limitations and next steps", "",
              LIMITS, "", "Run `python -m evaluation.run_benchmark` from the repository root. "
              "Input SHA-256 hashes and package versions are in [the summary](results/benchmark_summary.json).", ""]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
