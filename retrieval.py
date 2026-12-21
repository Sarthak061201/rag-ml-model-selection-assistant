"""Rank local scikit-learn summaries by lexical similarity."""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).parent / "data" / "passages.json"


class Retriever:
    def __init__(self):
        self.passages = json.loads(DATA.read_text(encoding="utf-8"))
        documents = [
            f"{p['topic']} {p['keywords']} {p['text']}" for p in self.passages
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.index = self.vectorizer.fit_transform(documents)

    def search(self, question, limit=3):
        """Return up to limit matching passages, best first."""
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.index)[0]
        ranking = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [
            {**self.passages[i], "score": float(scores[i])}
            for i in ranking if scores[i] > 0
        ][:max(0, limit)]
