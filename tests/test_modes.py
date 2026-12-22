import os
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from evaluation import live
from retrieval import Retriever


class ModeTests(unittest.TestCase):
    def setUp(self):
        self.send = self.enterContext(patch("httpx.Client.send", side_effect=AssertionError("Network")))
        self.addCleanup(self.send.assert_not_called)
        self.enterContext(patch.dict(os.environ))
        for name in ("MODELLENS_MODE", "NVIDIA_API_KEY"):
            os.environ.pop(name, None)
        self.enterContext(patch("settings.dotenv_values", return_value={}))

    def start(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        self.ui = AppTest.from_file(str(app), default_timeout=30).run()
        self.assertFalse(self.ui.exception)

    def click(self, name):
        self.ui.button(key=name).click().run()
        self.assertFalse(self.ui.exception)

    def html(self):
        return "".join(e.value for e in self.ui.get("html"))

    def test_start_without_dotenv_or_key(self):
        self.start()
        self.assertIn("Public Demo Mode", self.html())
        self.assertNotIn("generate", [b.key for b in self.ui.button])
        self.ui.text_area[0].set_value("  ")
        self.click("search")
        self.assertTrue(self.ui.warning)

    def test_key_and_query_parameter_cannot_enable_generation(self):
        os.environ["NVIDIA_API_KEY"] = "mock"
        self.start()
        self.ui.query_params["MODELLENS_MODE"] = "development"
        with patch("llm.generate") as generate:
            for i in range(4):
                self.click(f"example_{i}")
                self.assertIn("Prewritten demo", self.html())
                self.assertEqual(self.html().count('class="claim"'), 3)
                for rank in range(1, 4):
                    self.assertIn(f'href="#source-{rank}"', self.html())
                self.click("clear")
            generate.assert_not_called()

    def test_custom_question_uses_actual_ranking(self):
        os.environ["MODELLENS_MODE"] = "demo"
        self.start()
        self.click("example_1")
        question = "Which metrics suit an imbalanced classification dataset?"
        self.ui.text_area[0].set_value(question)
        self.click("search")
        self.assertNotIn('class="claim"', self.html())
        for rank, item in enumerate(Retriever().search(question), 1):
            self.assertEqual(self.ui.subheader[rank - 1].value, f"[{rank}] {item['topic']}")
            self.assertIn(f'{item["score"]:.3f}', self.html())
            self.assertTrue(any(item["url"] in e.value for e in self.ui.markdown))

    def test_invalid_mode_fails_closed(self):
        os.environ.update(MODELLENS_MODE="Development", NVIDIA_API_KEY="mock")
        self.start()
        self.assertIn("Public Demo Mode", self.html())
        with self.assertRaisesRegex(SystemExit, "development"):
            live.run([])

    def test_missing_private_credentials_preserves_evidence(self):
        os.environ["MODELLENS_MODE"] = "development"
        self.start()
        self.click("example_0")
        with patch("streamlit.secrets", {}):
            self.click("generate")
        self.assertIn("NVIDIA_API_KEY", self.ui.warning[0].value)
        self.assertEqual(len(self.ui.subheader), 3)

    def test_private_request_requires_explicit_action(self):
        os.environ.update(MODELLENS_MODE="development", NVIDIA_API_KEY="mock")
        with patch("llm.generate", side_effect=RuntimeError("sensitive detail")) as generate:
            self.start()
            self.click("example_1")
            self.click("search")
            generate.assert_not_called()
            self.click("generate")
            generate.assert_called_once()
            self.assertNotIn("sensitive detail", self.ui.warning[0].value)
            os.environ["MODELLENS_MODE"] = "demo"
            self.ui.run()
            self.assertFalse(self.ui.warning)

    def test_length_limit(self):
        self.start()
        self.assertEqual(self.ui.text_area[0].max_chars, 2000)
        # Simulate a client bypassing Streamlit's own length check.
        with patch("streamlit.text_area", return_value="SVM" * 667):
            self.click("search")
        self.assertIn("2,000", self.ui.warning[0].value)
        self.assertFalse(self.ui.subheader)

    def test_dashboard_requires_only_public_artifacts(self):
        self.start()
        read = Path.read_text

        def public_only(path, *args, **kwargs):
            self.assertNotIn("private", path.parts)
            return read(path, *args, **kwargs)

        with patch.object(Path, "read_text", public_only):
            self.click("nav_Evaluation")
        self.assertIn("Current by category", self.html())
        self.assertIn("25/27", self.html())
