"""Run with python -m evaluation.run_benchmark. No provider imports offline."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer

from retrieval import DATA, Retriever
from .metrics import NAMES, latency, macro, score, scope

ROOT = Path(__file__).parent
BENCH = ROOT / "benchmark.json"
OUTPUT = ROOT / "results"
DISTRIBUTION = {"Classification": 8, "Regression": 7, "Evaluation metrics": 8,
                "Preprocessing": 7, "Cross-validation": 5, "Class imbalance": 5,
                "Out of scope": 10}
REPEATS = 20


class Baseline(Retriever):
    """Use the same cosine ranking, title and text with default unigram TF-IDF."""
    def __init__(self):
        self.passages = json.loads(DATA.read_text(encoding="utf8"))
        self.vectorizer = TfidfVectorizer()
        self.index = self.vectorizer.fit_transform(
            [p["topic"] + " " + p["text"] for p in self.passages])


def validate(rows, topics):
    ids, questions = set(), set()
    fields = ("id", "question", "category", "behavior", "difficulty", "explanation")
    if not isinstance(rows, list):
        raise ValueError("Expected an array")
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str)
                                            or not row[k].strip() for k in fields):
            raise ValueError("Missing benchmark field")
        labels = row.get("relevant")
        outside = row["category"] == "Out of scope"
        if (not isinstance(labels, list) or any(not isinstance(t, str) or t not in topics for t in labels)
                or len(set(labels)) != len(labels) or bool(labels) == outside
                or row["behavior"] != ("reject" if outside else "answer")
                or row["difficulty"] not in {"beginner", "intermediate"}):
            raise ValueError("Invalid ground truth")
        question = row["question"].strip().casefold()
        if row["id"] in ids or question in questions:
            raise ValueError("Duplicate benchmark entry")
        ids.add(row["id"])
        questions.add(question)
    if Counter(q["category"] for q in rows) != DISTRIBUTION:
        raise ValueError("Incorrect distribution")
    return rows


def dataset():
    passages = json.loads(DATA.read_text(encoding="utf8"))
    topics = {p["topic"] for p in passages}
    if len(topics) != len(passages):
        raise ValueError("Duplicate passage identifiers")
    return validate(json.loads(BENCH.read_text(encoding="utf8")), topics)


def measure(rows, repeats=REPEATS):
    systems, summary, details = {}, {}, []
    for name, factory in (("baseline", Baseline), ("current", Retriever)):
        start = perf_counter()
        systems[name] = factory()
        summary[name] = {"build_ms": (perf_counter() - start) * 1000}
    # This untimed pass fixes the ranks and warms both indexes.
    for q in rows:
        item = {"id": q["id"]}
        for name, system in systems.items():
            item[name] = [p["topic"] for p in system.search(q["question"])]
        details.append(item)

    inside = [q for q in rows if q["behavior"] == "answer"]
    samples = {name: [] for name in systems}
    for turn in range(repeats):
        order = list(systems) if turn % 2 == 0 else list(reversed(systems))
        for q in inside:
            for name in order:
                search = systems[name].search
                question = q["question"]
                start = perf_counter()
                search(question)
                samples[name].append((perf_counter() - start) * 1000)

    for name in systems:
        pairs = [(q, d[name]) for q, d in zip(rows, details, strict=True)]
        scores = [(q["category"], score(rank, q["relevant"])) for q, rank in pairs if q["relevant"]]
        summary[name].update(metrics=macro([s for _, s in scores]),
                             categories={c: macro([s for cat, s in scores if cat == c])
                                         for c in DISTRIBUTION if c != "Out of scope"},
                             latency_ms=latency(samples[name]),
                             scope=scope([(q["behavior"], rank) for q, rank in pairs]))
    summary["delta"] = {group: {k: value - summary["baseline"][group][k]
                                for k, value in summary["current"][group].items()}
                        for group in ("metrics", "latency_ms", "scope")}
    summary["meta"] = {
        "version": "1.0", "date_utc": datetime.now(timezone.utc).date().isoformat(),
        "distribution": DISTRIBUTION, "repeats": repeats, "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "openai", "pydantic", "streamlit")},
        "hashes": {p.name: sha256(p.read_text(encoding="utf8").encode()).hexdigest()
                   for p in (BENCH, DATA, DATA.parent.parent / "retrieval.py")}}
    return summary, details


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Separate, approved NVIDIA sample only")
    args = parser.parse_args()
    rows = dataset()
    OUTPUT.mkdir(exist_ok=True)
    if args.live:
        from .live import run
        run(rows)
        return
    summary, details = measure(rows)
    save(OUTPUT / "retrieval_results.json", details)
    save(OUTPUT / "benchmark_summary.json", summary)
    from .report import publish
    publish(rows, summary, details)


if __name__ == "__main__":
    main()
