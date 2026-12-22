import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import llm
from retrieval import Retriever

QUESTION = "Which metrics suit an imbalanced classification dataset?"
CLAIM = {"section": "metrics", "text": "Compare balanced accuracy.", "source": 1}


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.passages = Retriever().search(QUESTION)
        # Intercept the SDK before any HTTP traffic leaves the process.
        self.send = self.enterContext(patch("httpx.Client.send"))
        self.reply(json.dumps({"claims": [CLAIM]}))

    def reply(self, content, status=200):
        self.send.return_value = httpx.Response(
            status, request=httpx.Request("POST", llm.BASE_URL),
            json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        )

    def generate(self):
        return llm.generate(QUESTION, self.passages, "mock")

    def test_success_and_grounded_request(self):
        self.assertEqual(self.generate()[0].model_dump(), CLAIM)
        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        self.assertEqual(str(request.url), "https://integrate.api.nvidia.com/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["model"], "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertFalse(body["stream"])
        self.assertEqual(body["max_tokens"], 1000)
        prompt = json.loads(body["messages"][1]["content"])
        self.assertEqual(prompt["question"], QUESTION)
        for number, passage in enumerate(self.passages, 1):
            self.assertIn(passage["text"], prompt["passages"][f"[{number}]"])

    def test_missing_key(self):
        with self.assertRaisesRegex(llm.RecommendationError, "NVIDIA_API_KEY"):
            llm.generate(QUESTION, self.passages, None)
        self.send.assert_not_called()

    def test_no_passages(self):
        self.assertEqual(llm.generate("xyzzy", [], "mock"), [])
        self.send.assert_not_called()

    def test_insufficient_evidence(self):
        self.reply('{"claims":[]}')
        self.assertEqual(self.generate(), [])

    def test_citation_validation(self):
        for override in [{"source": 0}, {"source": 4}, {"source": True},
                         {"text": "Fake [7]"}, {"text": "https://example.org"}]:
            with self.subTest(override=override):
                self.reply(json.dumps({"claims": [CLAIM | override]}))
                with self.assertRaises(llm.RecommendationError):
                    self.generate()

    def test_invalid_or_empty_response(self):
        for content in [None, " ", "invalid", '{"claims":[{}]}']:
            self.reply(content)
            with self.assertRaises(llm.RecommendationError):
                self.generate()

    def test_wrong_source_for_acronym(self):
        for term in ("SVM", "SVMs"):
            misplaced = CLAIM | {"text": f"Evaluate {term} on the test split."}
            self.reply(json.dumps({"claims": [misplaced, CLAIM]}))
            self.assertEqual([c.model_dump() for c in self.generate()], [CLAIM])
            self.reply(json.dumps({"claims": [misplaced]}))
            self.assertEqual(self.generate(), [])

    def test_supported_acronym(self):
        self.reply(json.dumps({"claims": [CLAIM | {"text": "Compare MAE and MSE."}]}))
        results = Retriever().search("regression metrics MAE MSE")
        self.assertEqual(len(llm.generate("Compare metrics", results, "mock")), 1)

    def test_output_limits(self):
        self.reply(json.dumps({"claims": [CLAIM] * 9}))
        with self.assertRaisesRegex(llm.RecommendationError, "Too many"):
            self.generate()
        self.send.return_value = httpx.Response(
            200, request=httpx.Request("POST", llm.BASE_URL),
            json={"choices": [{"finish_reason": "length",
                               "message": {"role": "assistant", "content": "{"}}]},
        )
        with self.assertRaisesRegex(llm.RecommendationError, "output limit"):
            self.generate()

    def test_request_errors(self):
        for status, message in [(400, "parameters"), (422, "parameters"), (404, "endpoint")]:
            self.reply("private diagnostic", status)
            with self.assertRaisesRegex(llm.RecommendationError, message) as caught:
                self.generate()
            self.assertNotIn("private diagnostic", str(caught.exception))

    def test_api_failures(self):
        for status, message in [(401, "key"), (403, "access"), (429, "rate limit"), (500, "unavailable")]:
            self.reply("private diagnostic", status)
            with self.assertRaisesRegex(llm.RecommendationError, message) as caught:
                self.generate()
            self.assertNotIn("private diagnostic", str(caught.exception))
        self.assertEqual(self.send.call_count, 4)

    def test_network_errors(self):
        for error, message in [(httpx.ConnectError, "connect"), (httpx.ReadTimeout, "timed out")]:
            self.send.side_effect = error("private diagnostic")
            with self.assertRaisesRegex(llm.RecommendationError, message):
                self.generate()

    def test_ui_rerun_and_fallback(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        ui = AppTest.from_file(str(app), default_timeout=30)
        ui.secrets["NVIDIA_API_KEY"] = "mock"
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "", "MODELLENS_MODE": "development"}):
            ui.run()
            ui.text_area[0].set_value(QUESTION)
            ui.button(key="generate").click().run()
            ui.run()
            self.assertFalse(ui.exception)
            self.send.assert_called_once()
            self.assertTrue(any("balanced accuracy. [1]" in re.sub("<[^>]*>", "", t.value).replace("&nbsp;", " ")
                                for t in ui.get("html")))
            self.assertTrue(any(self.passages[0]["url"] in m.value and "[1]" in m.value
                                for m in ui.markdown))
            self.reply("private diagnostic", 429)
            ui.button(key="generate").click().run()
            self.assertIn("rate limit", ui.warning[0].value)
            self.assertEqual(len(ui.subheader), 3)
            self.assertFalse(ui.exception)
            self.assertFalse(any("balanced accuracy. [1]" in re.sub("<[^>]*>", "", t.value).replace("&nbsp;", " ")
                                for t in ui.get("html")))
