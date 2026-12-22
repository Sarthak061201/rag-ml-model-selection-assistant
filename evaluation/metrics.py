"""Binary ranking metrics and scope decisions, independent of the retrievers."""
from math import ceil, log2
from statistics import mean, median

NAMES = ("Hit@1", "Hit@3", "Precision@3", "Recall@3", "MRR@3", "nDCG@3")


def score(ranked, relevant):
    gold = set(relevant)
    if not gold:
        raise ValueError("Use scope rates for unanswerable queries")
    hits = []
    for rank, topic in enumerate(ranked[:3], 1):
        if topic in gold and topic not in ranked[:rank-1]:
            hits.append(rank)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(3, len(gold)) + 1))
    dcg = sum(1 / log2(i + 1) for i in hits)
    return dict(zip(NAMES, (int(1 in hits), int(bool(hits)), len(hits) / 3,
                            len(hits) / len(gold), 1 / hits[0] if hits else 0, dcg / ideal)))


def macro(rows):
    return {key: mean(row[key] for row in rows) for key in NAMES}


def scope(pairs):
    outside = [bool(result) for behavior, result in pairs if behavior == "reject"]
    inside = [bool(result) for behavior, result in pairs if behavior == "answer"]
    return {"correct_rejection": outside.count(False) / len(outside),
            "false_acceptance": outside.count(True) / len(outside),
            "incorrect_rejection": inside.count(False) / len(inside)}


def latency(samples):
    return {"mean": mean(samples), "median": median(samples),
            "p95": sorted(samples)[ceil(.95 * len(samples)) - 1]}
