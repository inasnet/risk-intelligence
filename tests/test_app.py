import unittest
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest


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


if __name__ == "__main__":
    unittest.main()
