"""One explicitly authorized batch. Never import from the dashboard."""
import json
import logging
from pathlib import Path
from statistics import mean
from time import perf_counter

import llm
from retrieval import Retriever
from settings import development_enabled, setting

ROOT = Path(__file__).parent
SAMPLE = ("C02", "R07", "M03", "P04", "V03", "I04", "M01", "O04", "O08")
SVM = {"id": "SVM", "question": "Should I normalize my features before using SVM?",
       "behavior": "answer"}


def plan(rows):
    lookup = {row["id"]: row for row in rows}
    return [SVM] + [lookup[k] for k in SAMPLE]


def collect(rows, key, folder):
    batch = plan(rows)
    if len(batch) > 10 or llm.MODEL != "nvidia/nemotron-3.5-super-vl-120b-a12b":
        raise ValueError("Invalid live configuration")
    retriever = Retriever()
    folder.mkdir(exist_ok=True)
    try:
        (folder / "started.lock").touch(exist_ok=False)
    except FileExistsError:
        raise SystemExit("Live batch already started. No additional requests allowed.") from None
    records = []
    for q in batch:
        passages = retriever.search(q["question"])
        record = {"id": q["id"], "expected": q["behavior"], "question": q["question"],
                  "topics": [p["topic"] for p in passages], "outcome": "local"}
        records.append(record)
        if passages:
            start = perf_counter()
            try:
                claims = llm.generate(q["question"], passages, key, audit=record)
                record["outcome"] = ("answer" if claims else
                                     "filtered" if record["claims"] else "abstain")
                record["delivered"] = [c.model_dump() for c in claims]
            except llm.RecommendationError as error:
                record.update(outcome="error", diagnostic=str(error))
            record["seconds"] = perf_counter() - start
            for claim in record.get("claims", []):
                claim["supported"] = None
            if record["outcome"] == "answer":
                record["relevant"] = None
            if record["outcome"] == "abstain":
                record["appropriate"] = None
        # Never copy generated content to the public results.
        payload = json.dumps(records, ensure_ascii=False, indent=2)
        (folder / "review.json").write_text(payload.replace(key, "[removed]"), encoding="utf8")
    return records


def aggregate(records):
    attempted = [r for r in records if "seconds" in r]
    claims = [(r, c) for r in records for c in r.get("claims", [])]
    successes = sum(bool(r.get("api_success")) for r in attempted)
    stats = {"requests": len(attempted), "api_successes": successes,
             "valid_json_responses": sum(bool(r.get("schema_valid")) for r in attempted),
             "citation_ids": len(claims),
             "valid_ids": sum(1 <= c["source"] <= len(r["topics"]) for r, c in claims),
             "local_rejections": len(records) - len(attempted),
             "llm_abstentions": sum(r["outcome"] == "abstain" for r in records),
             "filtered_empty": sum(r["outcome"] == "filtered" for r in records),
             "validation_or_api_errors": sum(r["outcome"] == "error" for r in records)}
    if attempted:
        stats["api_success_percent"] = round(100 * successes / len(attempted), 2)
        stats["mean_seconds"] = round(mean(r["seconds"] for r in attempted), 3)
    for label, values in (("supported", [c["supported"] for _, c in claims]),
                          ("relevant", [r["relevant"] for r in records if "relevant" in r]),
                          ("appropriate_abstentions", [r["appropriate"] for r in records if "appropriate" in r])):
        reviewed = [v for v in values if type(v) is bool]
        stats[label + "_pending"] = len(values) - len(reviewed)
        if reviewed:
            stats[label] = sum(reviewed)
            stats[label + "_reviewed"] = len(reviewed)
    if "supported" in stats:
        stats["unsupported"] = stats["supported_reviewed"] - stats["supported"]
    svm = [c for r, c in claims if r["id"] == "SVM"]
    stats["svm_claims"] = len(svm)
    stats["svm_reviewed"] = sum(type(c["supported"]) is bool for c in svm)
    if stats["svm_reviewed"]:
        stats["svm_unsupported"] = sum(c["supported"] is False for c in svm)
    stats["answers_to_unrelated"] = sum(r["expected"] == "reject" and r["outcome"] == "answer"
                                        for r in records)
    stats["in_scope_abstentions"] = sum(r["expected"] == "answer" and r["outcome"] == "abstain"
                                        for r in records)
    # Keep independent human annotations separate from the assistant's preliminary review.
    for field, group in (("supported", [c for _, c in claims]),
                         ("relevant", records), ("appropriate", records),
                         ("svm_supported", svm)):
        key = "assistant_" + field.removeprefix("svm_")
        values = [item[key] for item in group if type(item.get(key)) is bool]
        if values:
            stats["assistant_" + field] = sum(values)
            stats["assistant_" + field + "_total"] = len(values)
    return stats


def publish_review(root=ROOT):
    from .report import publish
    output = root / "results"
    read = lambda path: json.loads(path.read_text(encoding="utf8"))
    stats = aggregate(read(root / "private/review.json"))
    (output / "live_summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n",
                                              encoding="utf8")
    publish(read(root / "benchmark.json"), read(output / "benchmark_summary.json"),
            read(output / "retrieval_results.json"), root)


def run(rows):
    logging.disable(logging.CRITICAL)
    if not (ROOT / "results/benchmark_summary.json").exists():
        raise SystemExit("Run the offline benchmark first.")
    if not development_enabled():
        raise SystemExit("Live evaluation requires private development mode.")
    key = (setting("NVIDIA_API_KEY") or "").strip()
    if not key:
        raise SystemExit("NVIDIA_API_KEY is missing.")
    collect(rows, key, ROOT / "private")
    publish_review()


if __name__ == "__main__":
    publish_review()
