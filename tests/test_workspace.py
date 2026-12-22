import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import llm
from retrieval import Retriever
from workspace import GROUPS, read_trials


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.generate = self.enterContext(patch("llm.generate"))
        self.enterContext(patch.dict("os.environ", {"NVIDIA_API_KEY": "mock", "MODELLENS_MODE": "development"}))
        self.ui = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                    default_timeout=30).run()
        self.assertFalse(self.ui.exception)

    def click(self, key):
        self.ui.button(key=key).click().run()
        self.assertFalse(self.ui.exception)

    def markup(self):
        return "".join(element.value for element in self.ui.get("html"))

    def test_examples_and_clear(self):
        for i, keyword in enumerate(["imbalanced", "house prices", "SVM", "recall"]):
            self.click(f"example_{i}")
            self.assertIn(keyword, self.ui.text_area[0].value)
        self.click("search")
        self.assertTrue(self.ui.subheader)
        self.click("clear")
        self.assertEqual(self.ui.text_area[0].value, "")
        self.assertFalse(self.ui.subheader)
        self.generate.assert_not_called()

    def test_navigation_and_evidence(self):
        self.generate.return_value = [llm.Claim(section="metrics", text="Compare recall.", source=2)]
        self.click("example_0")
        question = self.ui.text_area[0].value
        self.click("generate")
        self.click("nav_About")
        self.assertIn("TF-IDF retrieval", self.markup())
        self.click("nav_Assistant")
        self.assertEqual(self.ui.text_area[0].value, question)
        self.assertIn('href="#source-2"', self.markup())
        for i, p in enumerate(Retriever().search(question), 1):
            self.assertIn(f'{p["score"]:.3f}', self.markup())
            self.assertEqual(self.ui.subheader[i - 1].proto.anchor, f"source-{i}")
            self.assertTrue(any(p["url"] in link.value for link in self.ui.markdown))
        self.ui.run()
        self.generate.assert_called_once()

    def test_escaped_claim(self):
        self.generate.return_value = [llm.Claim(section="metrics", text="<script>bad()</script>", source=1)]
        self.click("example_0")
        self.click("generate")
        self.assertIn("&lt;script&gt;", self.markup())
        self.assertNotIn("<script>", self.markup())

    def test_library(self):
        self.click("nav_Knowledge Base")
        topics = {p["topic"] for p in Retriever().passages}
        self.assertEqual(set.union(*GROUPS.values()), topics)
        self.assertEqual({e.label for e in self.ui.expander[:-1]}, topics)
        self.ui.selectbox[0].select("Metrics").run()
        self.ui.text_input[0].set_value("balanced accuracy").run()
        self.assertEqual(self.ui.expander[0].label, "Balanced accuracy")
        self.ui.text_input[0].set_value("unmatchedterm").run()
        self.assertIn("No passages", self.ui.info[0].value)
        self.ui.button(key="reset_filters").click().run()
        self.assertEqual(len(self.ui.expander), len(topics) + 1)
        self.generate.assert_not_called()

    def test_evaluation(self):
        self.click("nav_Evaluation")
        self.assertEqual(len(read_trials()), 6)
        self.assertIn("25/27", self.markup())
        self.assertEqual(self.markup().count('class="bar"'), 5)
        self.assertIn("retest", self.markup())
        self.assertTrue(any("1.05 ms" in m.value for m in self.ui.markdown))
        self.assertIn("cannot verify meaning", self.ui.warning[0].value)
        self.generate.assert_not_called()
