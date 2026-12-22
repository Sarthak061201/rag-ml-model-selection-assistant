import unittest
from unittest.mock import patch
from pathlib import Path

from streamlit.testing.v1 import AppTest

from retrieval import Retriever


EXAMPLES = [
    ("Which baseline gives probabilities for binary classification?", "Logistic regression"),
    ("How can I predict continuous house prices?", "Linear regression"),
    ("Which metrics suit an imbalanced classification dataset?", "Balanced accuracy"),
    ("How do I penalize false alarms in fraud alerts?", "Precision"),
    ("What metric counts missed positive cases?", "Recall"),
    ("How do I compare models with k-fold validation?", "Cross-validation"),
    ("Should I scale features for SVM and KNN?", "Feature scaling"),
    ("What ensemble averages decision trees?", "Random forest"),
]


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever()

    def test_examples(self):
        for question, expected in EXAMPLES:
            with self.subTest(question=question):
                results = self.retriever.search(question)
                topics = [p["topic"] for p in results]
                print(question, "->", ", ".join(topics))
                self.assertEqual(len(results), 3)
                self.assertIn(expected, topics)
                scores = [p["score"] for p in results]
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertGreater(min(scores), 0)

    def test_sources(self):
        for passage in self.retriever.passages:
            self.assertTrue(passage["topic"].strip())
            self.assertTrue(passage["text"].strip())
            self.assertTrue(passage["url"].startswith("https://scikit-learn.org/stable/"))

    def test_algorithm_search(self):
        topics = [p["topic"] for p in self.retriever.search("Regression algorithms for sales")]
        self.assertIn("Linear regression", topics)
        self.assertTrue({"Decision trees", "Random forest", "K-nearest neighbors"} & set(topics))

    def test_scaling_variants(self):
        for verb in ("normalize", "normalise"):
            topics = [p["topic"] for p in self.retriever.search(f"{verb} features for SVM")]
            self.assertIn("Feature scaling", topics)
            self.assertNotIn("Linear regression", topics)

    def test_incidental_words(self):
        self.assertEqual(self.retriever.search("Which telescope should I consider using?"), [])

    def test_no_matches(self):
        for query in ["", "  ", "the and", "xyzzy"]:
            self.assertEqual(self.retriever.search(query), [])


class InterfaceTests(unittest.TestCase):
    def test_unrelated_generation_stays_local(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        with patch.dict("os.environ", MODELLENS_MODE="development"), patch("llm.generate") as generate:
            ui = AppTest.from_file(str(app), default_timeout=30).run()
            ui.text_area[0].set_value("What is the capital of France?")
            ui.button(key="generate").click().run()
            self.assertIn("No matching ML documentation", ui.info[0].value)
            generate.assert_not_called()

    def test_search_and_empty_states(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        ui = AppTest.from_file(str(app), default_timeout=30).run()
        ui.button(key="search").click().run()
        self.assertEqual(len(ui.warning), 1)
        ui.text_area[0].set_value("xyzzy")
        ui.button(key="search").click().run()
        self.assertEqual(len(ui.info), 1)
        ui.text_area[0].set_value(EXAMPLES[2][0])
        ui.button(key="search").click().run()
        self.assertFalse(ui.exception)
        self.assertEqual(len(ui.subheader), 3)
        links = [m for m in ui.markdown if "https://scikit-learn.org/" in m.value]
        self.assertEqual(len(links), 3)
