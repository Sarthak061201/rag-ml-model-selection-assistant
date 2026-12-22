import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from evaluation import live
from evaluation.metrics import latency, score, scope
from evaluation.report import failures, live_status, publish
from evaluation.run_benchmark import Baseline, dataset, measure, validate, ROOT
from retrieval import Retriever


class MetricTests(unittest.TestCase):
    def test_two_relevant(self):
        result = score(["x", "a", "b"], ["a", "b"])
        self.assertEqual(result["Hit@1"], 0)
        self.assertEqual(result["Hit@3"], 1)
        self.assertAlmostEqual(result["Precision@3"], 2/3)
        self.assertEqual(result["Recall@3"], 1)
        self.assertEqual(result["MRR@3"], .5)
        self.assertAlmostEqual(result["nDCG@3"], (.630929754 + .5) / 1.630929754)

    def test_short_and_duplicate(self):
        for ranked in (["a"], ["a", "a", "x", "b"]):
            result = score(ranked, ["a", "b"])
            self.assertEqual(result["Hit@1"], 1)
            self.assertEqual(result["Precision@3"], 1/3)
            self.assertEqual(result["Recall@3"], .5)
            self.assertAlmostEqual(result["nDCG@3"], 1 / 1.630929754)

    def test_empty_and_rank_four(self):
        for ranked in ([], ["x", "y", "z", "a"]):
            self.assertFalse(any(score(ranked, ["a"]).values()))
        with self.assertRaises(ValueError):
            score([], [])

    def test_scope_and_latency(self):
        self.assertEqual(scope([("reject", []), ("reject", ["a"]), ("answer", [])]),
                         dict(correct_rejection=.5, false_acceptance=.5, incorrect_rejection=1))
        self.assertEqual(latency(list(range(20, 0, -1))), dict(mean=10.5, median=10.5, p95=19))


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.rows = dataset()
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.send = self.enterContext(patch("httpx.Client.send", side_effect=AssertionError("Network")))

    def test_invalid(self):
        topics = {p["topic"] for p in Retriever().passages}
        self.assertEqual(len(self.rows), 50)
        for change in ({"id": "C02"}, {"behavior": "reject"}, {"difficulty": "none"},
                       {"question": ""}, {"category": "Unknown"}, {"relevant": []},
                       {"relevant": ["Unknown"]}, {"relevant": ["Recall", "Recall"]}):
            rows = copy.deepcopy(self.rows)
            rows[0].update(change)
            with self.assertRaises(ValueError):
                validate(rows, topics)
        with self.assertRaises(ValueError):
            validate(self.rows[:-1], topics)

    def test_comparison_and_report(self):
        baseline = Baseline()
        self.assertEqual(baseline.passages, Retriever().passages)
        self.assertEqual(baseline.vectorizer.ngram_range, (1, 1))
        self.assertIsNone(baseline.vectorizer.preprocessor)
        summary, details = measure(self.rows, 2)
        stored = json.loads((ROOT / "results/retrieval_results.json").read_text())
        self.assertEqual(details, stored)
        for k, v in summary["delta"]["metrics"].items():
            self.assertAlmostEqual(v, summary["current"]["metrics"][k] - summary["baseline"]["metrics"][k])
        publish(self.rows, summary, details, self.folder)
        report = (self.folder / "REPORT.md").read_text(encoding="utf8")
        self.assertIn("Pending", report)
        self.assertIn("nDCG@3", report)
        for case in failures(self.rows, details)["False acceptance"]:
            self.assertIn(case, report)
        self.send.assert_not_called()

    def test_live_budget_and_privacy(self):
        self.send.side_effect = None
        claims = [{"text": "Private example", "section": "metrics", "source": 1}]
        self.send.return_value = httpx.Response(200, request=httpx.Request("POST", "https://example.org"),
            json={"choices": [{"message": {"role": "assistant", "content": json.dumps({"claims": claims})}}]})
        records = live.collect(self.rows, "mock", self.folder)
        stats = live.aggregate(records)
        self.assertEqual(self.send.call_count, 10)
        self.assertEqual(stats["valid_ids"], 10)
        self.assertEqual(stats["supported_pending"], 10)
        self.assertNotIn("unsupported", stats)
        self.assertNotIn("Private example", json.dumps(stats))
        with self.assertRaises(SystemExit):
            live.collect(self.rows, "mock", self.folder)
        self.assertEqual(self.send.call_count, 10)

    def test_invalid_ids_and_abstentions(self):
        payloads = ['{"claims":[{"text":"A","section":"metrics","source":8}]}',
                    '{"claims":[]}', 'invalid']
        self.send.side_effect = [httpx.Response(200, request=httpx.Request("POST", "https://example.org"),
            json={"choices": [{"message": {"role": "assistant", "content": content}}]})
            for content in payloads]
        with patch.object(live, "SAMPLE", ("O08", "C02", "O01")):
            records = live.collect(self.rows, "mock", self.folder)
        stats = live.aggregate(records)
        self.assertEqual(stats["valid_json_responses"], 2)
        self.assertEqual(stats["valid_ids"], 0)
        self.assertEqual(stats["llm_abstentions"], 1)
        self.assertEqual(stats["local_rejections"], 1)
        self.assertEqual(stats["api_successes"], 3)
        self.assertEqual(self.send.call_count, 3)

    def test_failed_attempt_and_review_publication(self):
        self.send.side_effect = httpx.ConnectError("private diagnostic")
        with patch.object(live, "SAMPLE", ()):
            failed = live.collect(self.rows, "mock", self.folder)
        self.assertEqual(self.send.call_count, 1)
        self.assertEqual(live.aggregate(failed)["api_successes"], 0)
        record = dict(id="SVM", expected="answer", seconds=1, api_success=True,
                      schema_valid=True, topics=["Feature scaling"], outcome="answer",
                      relevant=True, claims=[dict(text="private claim", source=1, supported=False)])
        stats = live.aggregate([record])
        (self.folder / "results").mkdir()
        (self.folder / "results/live_summary.json").write_text(json.dumps(stats))
        status = live_status(self.folder)
        self.assertIn("svm unsupported · 1", status)
        self.assertNotIn("private", status)
        self.assertEqual(self.send.call_count, 1)

    def test_dashboard_offline_and_missing(self):
        with patch("evaluation.run_benchmark.measure") as run, patch("llm.generate") as generate:
            for root in [ROOT, self.folder]:
                ui = AppTest.from_string(
                    f"from pathlib import Path\nfrom evaluation.dashboard import benchmark\n"
                    f"benchmark(Path({str(root)!r}))", default_timeout=30).run()
                self.assertFalse(ui.exception)
                if root == ROOT:
                    self.assertTrue(any("Current by category" in h.value for h in ui.get("html")))
                    self.assertTrue(any("False acceptance" in e.label for e in ui.expander))
                else:
                    self.assertIn("unavailable", ui.info[0].value)
            run.assert_not_called()
            generate.assert_not_called()
            self.send.assert_not_called()
