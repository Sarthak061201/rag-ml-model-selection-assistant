"""Rank local scikit-learn summaries by lexical similarity."""

import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).parent / "data" / "passages.json"


# Keep generic conversational terms from matching incidental phrasing in summaries.
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {
    "consider", "use", "using", "try", "like", "model", "models", "high", "low",
    "need", "help", "best", "work", "want", "does", "better", "choose",
})


def normalize(text):
    text = re.sub(r"\b(normalize|normalise|normalisation)\b", "normalization", text.lower())
    return re.sub(r"\balgorithms\b", "algorithm", text)


class Retriever:
    def __init__(self):
        self.passages = json.loads(DATA.read_text(encoding="utf-8"))
        documents = [
            f"{p['topic']} {p['keywords']} {p['text']}" for p in self.passages
        ]
        self.vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, preprocessor=normalize, ngram_range=(1, 2))
        self.index = self.vectorizer.fit_transform(documents)

    def search(self, question, limit=3):
        """Return up to limit matching passages, best first."""
        if not question.strip() or limit <= 0:
            return []
        query = self.vectorizer.transform([question])
        if not query.nnz:
            return []
        scores = cosine_similarity(query, self.index)[0]
        ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [
            {**self.passages[i], "score": float(scores[i])}
            for i in ranking if scores[i] > 0
        ][:max(0, limit)]
