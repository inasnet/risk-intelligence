import json
import unittest
from unittest.mock import patch, MagicMock
import numpy as np
from mcdm_methods import (ranking, ranking_table, triangular_from_scores,
                          intuitionistic_from_scores, vikor_compromise)
from ai_assistant import suggest_scores


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[9., 9.], [5., 5.], [1., 1.]])
        self.w = np.array([0.5, 0.5])
        self.names = ["High", "Medium", "Low"]

    def test_maut_fixed_bounds_and_independence(self):
        scores, ascending, _ = ranking(self.x, self.w, "MAUT")
        np.testing.assert_allclose(scores, [1, 0.5, 0])
        single, _, _ = ranking([[5, 5]], self.w, "MAUT")
        self.assertEqual(single[0], scores[1])
        self.assertFalse(ascending)

    def test_vikor_hand_calculated(self):
        scores, ascending, details = ranking(self.x, self.w, "VIKOR")
        np.testing.assert_allclose(details["S"], [0, 0.5, 1])
        np.testing.assert_allclose(details["R"], [0, 0.25, 0.5])
        np.testing.assert_allclose(scores, [0, 0.5, 1])
        self.assertTrue(ascending)
        np.testing.assert_array_equal(details["Compromise"], [True, False, False])

    def test_vikor_compromise_conditions(self):
        chosen, advantage, stable = vikor_compromise(
            np.array([0., 0.1, 1.]), np.array([0., 0.2, 1.]), np.array([0., 0.3, 1.]))
        self.assertEqual(chosen, [0, 1])
        self.assertFalse(advantage)
        self.assertTrue(stable)
        chosen, advantage, stable = vikor_compromise(
            np.array([0., 0.6, 1.]), np.array([0.2, 0., 1.]), np.array([0., 0.2, 1.]))
        self.assertEqual(chosen, [0, 1])
        self.assertTrue(advantage)
        self.assertFalse(stable)

    def test_fuzzy_topsis_exact_degenerate_triplets(self):
        # One criterion, triplets (9,9,9), (5,5,5), (1,1,1).
        x = self.x[:, :1]
        scores, _, _ = ranking(x, [1], "Fuzzy TOPSIS", fuzzy=np.repeat(x[:, :, None], 3, axis=2))
        np.testing.assert_allclose(scores, [1, 5/9, 1/9])

    def test_intuitionistic_topsis_hand_calculated(self):
        pairs = np.array([[[0.9, 0.0]], [[0.45, 0.45]], [[0.0, 0.9]]])
        scores, _, details = ranking(self.x[:, :1], [1], "Intuitionistic Fuzzy TOPSIS",
                                     intuitionistic=pairs)
        np.testing.assert_allclose(scores, [1, 0.5, 0])
        np.testing.assert_allclose(details["Ideal distance"], [0, 0.45, 0.9])

    def test_all_methods_order_ties_and_constant_columns(self):
        from mcdm_methods import RANKING_METHODS
        for method in RANKING_METHODS:
            with self.subTest(method=method):
                options = {"fuzzy": triangular_from_scores(self.x),
                           "intuitionistic": intuitionistic_from_scores(self.x)}
                table = ranking_table(self.x, self.w, method, self.names, **options)
                self.assertEqual(table["Risk"].tolist(), self.names)
                identical = np.full((3, 2), 5.)
                table = ranking_table(identical, self.w, method, self.names,
                                      fuzzy=triangular_from_scores(identical),
                                      intuitionistic=intuitionistic_from_scores(identical))
                self.assertTrue(np.isfinite(table["Score"]).all())
                self.assertEqual(table["Rank"].tolist(), [1, 1, 1])
                x = np.array([[9., 4.], [1., 4.]])
                score, _, _ = ranking(x, self.w, method,
                                      fuzzy=triangular_from_scores(x),
                                      intuitionistic=intuitionistic_from_scores(x))
                self.assertTrue(np.isfinite(score).all())

    def test_invalid_inputs(self):
        for method, options in [
            ("Fuzzy TOPSIS", {"fuzzy": np.ones((3, 2, 3)) * [3, 2, 1]}),
            ("Intuitionistic Fuzzy TOPSIS", {"intuitionistic": np.ones((3, 2, 2)) * 0.8}),
            ("Fuzzy TOPSIS", {}), ("Intuitionistic Fuzzy TOPSIS", {})]:
            with self.subTest(method=method), self.assertRaises(ValueError):
                ranking(self.x, self.w, method, **options)
        with self.assertRaises(ValueError):
            ranking(self.x, [0, 0], "VIKOR")


class AITests(unittest.TestCase):
    def fake_response(self, content):
        response = MagicMock()
        response.read.return_value = json.dumps({"choices": [
            {"message": {"content": json.dumps(content)}}]}).encode()
        response.__enter__.return_value = response
        return response

    def test_valid_response_and_request(self):
        data = {"scores": {"Probability": 7}, "explanations": {"Probability": "Estimation."}}
        with patch("ai_assistant.urlopen", return_value=self.fake_response(data)) as call:
            result = suggest_scores("Repeated incidents", "Cyber", ["Probability"], "test-key", "test-model")
        self.assertEqual(result, data)
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload["model"], "test-model")
        self.assertFalse(payload["store"])

    def test_invalid_response_and_missing_key(self):
        for value in [10, True, "7", None]:
            data = {"scores": {"P": value}, "explanations": {"P": "Reason"}}
            with patch("ai_assistant.urlopen", return_value=self.fake_response(data)):
                with self.assertRaises(ValueError):
                    suggest_scores("Description", "Risk", ["P"], "test-key", "test-model")
        with patch("ai_assistant.urlopen") as call:
            with self.assertRaises(ValueError):
                suggest_scores("Description", "Risk", ["P"], "", "test-model")
            call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
