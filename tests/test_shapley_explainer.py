import unittest

from shapley_explainer import explain


class ShapleyExplainerTests(unittest.TestCase):
    def test_additivity_for_linear_model(self):
        result = explain(lambda values: 2 * values[0] + 3 * values[1], [4, 5], [0, 0])
        self.assertEqual(result.baseline_prediction, 0.0)
        self.assertEqual(result.prediction, 23.0)
        self.assertEqual([round(item.value, 8) for item in result.attributions], [8.0, 15.0])
        self.assertAlmostEqual(sum(item.value for item in result.attributions), result.prediction - result.baseline_prediction)

    def test_interaction_is_shared_between_features(self):
        result = explain(lambda values: values[0] * values[1], [2, 4], [0, 0])
        self.assertAlmostEqual(result.attributions[0].value, 4.0)
        self.assertAlmostEqual(result.attributions[1].value, 4.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            explain(lambda values: sum(values), [], [])
        with self.assertRaises(ValueError):
            explain(lambda values: sum(values), [1], [0, 0])


if __name__ == "__main__":
    unittest.main()
