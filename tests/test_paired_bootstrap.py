import unittest

from src.paired_bootstrap import _counts, _f1, _gold_outcomes, _paired_bootstrap


class PairedBootstrapTests(unittest.TestCase):
    def test_nested_gold_entities_remain_independent(self):
        gold = [{("bod", 0, 1), ("sym", 0, 3)}]
        candidate = [{("bod", 0, 1)}]
        neural = [{("bod", 0, 1), ("sym", 0, 3)}]
        c_rows, c_types = _counts(gold, candidate)
        n_rows, n_types = _counts(gold, neural)
        self.assertEqual(c_rows[0].tolist(), [1, 1, 2])
        self.assertEqual(n_rows[0].tolist(), [2, 2, 2])
        self.assertAlmostEqual(float(_f1(n_rows.sum(axis=0)) - _f1(c_rows.sum(axis=0))), 1 / 3)
        outcomes = _gold_outcomes(gold, candidate, neural)["all"]
        self.assertEqual(outcomes["both_correct"], 1)
        self.assertEqual(outcomes["neural_only"], 1)

        # With identical paired rows, every bootstrap draw has the same gain.
        c_rows = c_rows.repeat(30, axis=0)
        n_rows = n_rows.repeat(30, axis=0)
        c_types = c_types.repeat(30, axis=0)
        n_types = n_types.repeat(30, axis=0)
        first = _paired_bootstrap(c_rows, n_rows, c_types, n_types, 200, 7)
        second = _paired_bootstrap(c_rows, n_rows, c_types, n_types, 200, 7)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["micro"]["lower_2_5_percentile"], 1 / 3)
        self.assertEqual(first["micro"]["fraction_at_or_below_zero"], 0)

    def test_extra_prediction_counts_as_false_positive(self):
        gold = [{("dis", 0, 1)}]
        pred = [{("dis", 0, 1), ("sym", 0, 1)}]
        rows, _ = _counts(gold, pred)
        self.assertEqual(rows[0].tolist(), [1, 2, 1])
        self.assertAlmostEqual(float(_f1(rows.sum(axis=0))), 2 / 3)


if __name__ == "__main__":
    unittest.main()
