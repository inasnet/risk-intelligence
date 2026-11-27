import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from mcdm_methods import triangular_from_scores, intuitionistic_from_scores


class AppTests(unittest.TestCase):
    def ready_app(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        risks = ["Credit risk", "Market risk", "Liquidity risk", "Operational risk", "Cybersecurity risk"]
        criteria = ["Probability", "Financial impact", "Detection difficulty", "Recovery time"]
        matrix = pd.DataFrame([[8, 7, 5, 4], [6, 8, 4, 5], [5, 6, 7, 3],
                               [4, 5, 6, 8], [7, 9, 8, 7]], index=risks, columns=criteria, dtype=float)
        app.session_state["matrix"] = matrix
        app.session_state["weights"] = {"AHP": {"values": np.full(4, 0.25), "matrix": None}}
        return app, matrix

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def test_fuzzy_save_ranking_comparison_and_sensitivity(self):
        app, matrix = self.ready_app()
        app.session_state["page"] = "Risk Assessment"
        app.run()
        for method in ["Fuzzy TOPSIS", "Intuitionistic Fuzzy TOPSIS"]:
            self.button(app, "Save " + method).click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertIn(method, app.session_state["fuzzy_data"])
        app.session_state["page"] = "Risk Ranking"
        app.run()
        selector = next(s for s in app.selectbox if s.label == "Ranking method")
        for method in selector.options:
            next(s for s in app.selectbox if s.label == "Ranking method").select(method).run()
            self.assertEqual(len(app.exception), 0, method)
            self.assertEqual(len(app.warning), 0, method)
            self.assertEqual(len(app.dataframe[0].value), 5)
        app.session_state["page"] = "Comparison & Sensitivity"
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.dataframe[0].value.shape, (5, 8))
        for method in ["VIKOR", "MAUT", "Fuzzy TOPSIS", "Intuitionistic Fuzzy TOPSIS"]:
            next(s for s in app.selectbox if s.label == "Method for sensitivity").select(method).run()
            self.assertEqual(len(app.exception), 0, method)

    def test_ai_without_server_key_is_disabled(self):
        app, _ = self.ready_app()
        app.session_state["page"] = "Risk Assessment"
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(self.button(app, "Propose scores with AI").disabled)
        self.assertFalse(any(t.label in ["OpenAI API key", "AI model"] for t in app.text_input))

    def test_ai_proposal_is_reviewed_before_application(self):
        app, matrix = self.ready_app()
        app.session_state["page"] = "Risk Assessment"
        app.session_state["fuzzy_data"] = {"old": {"values": []}}
        app.secrets["OPENAI_API_KEY"] = "fake-key"
        app.secrets["OPENAI_MODEL"] = "test-model"
        app.run()
        self.assertFalse(any(t.label in ["OpenAI API key", "AI model"] for t in app.text_input))
        app.text_area[0].set_value("Repeated defaults with large losses")
        proposal = {"scores": {c: 8 for c in matrix.columns},
                    "explanations": {c: "Estimate for review" for c in matrix.columns}}
        with patch("ai_assistant.suggest_scores", return_value=proposal) as request:
            self.button(app, "Propose scores with AI").click().run()
        self.assertEqual(request.call_args.args[-2:], ("fake-key", "test-model"))
        self.assertEqual(len(app.exception), 0)
        pd.testing.assert_frame_equal(app.session_state["matrix"], matrix)
        self.button(app, "Validate and apply these scores").click().run()
        self.assertEqual(len(app.exception), 0)
        np.testing.assert_array_equal(app.session_state["matrix"].iloc[0], [8, 8, 8, 8])
        self.assertEqual(app.session_state["weights"], {})
        self.assertEqual(app.session_state["fuzzy_data"], {})


if __name__ == "__main__":
    unittest.main()
