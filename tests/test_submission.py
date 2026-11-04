import unittest

from src.predict_test import build_submission, validate_submission, validate_unlabeled


class SubmissionTests(unittest.TestCase):
    def test_duplicate_text_rows_are_preserved_and_nested_spans_are_allowed(self):
        records = [{"text": "呼吸肌麻痹", "entities": []}, {"text": "呼吸肌麻痹"}]
        validate_unlabeled(records)
        output = build_submission(records, [
            [("bod", 0, 2), ("sym", 0, 4)], [("sym", 0, 4)]
        ])
        validate_submission(records, output)
        self.assertEqual(len(output), 2)
        self.assertEqual([len(row["entities"]) for row in output], [2, 1])
        self.assertEqual(set(output[0]["entities"][0]), {"start_idx", "end_idx", "type"})

    def test_rejects_wrong_order_or_invalid_offsets(self):
        records = [{"text": "咳嗽"}, {"text": "发热"}]
        output = build_submission(records, [[("sym", 0, 1)], []])
        with self.assertRaises(ValueError):
            validate_submission(records, output[::-1])
        output[0]["entities"][0]["end_idx"] = 2
        with self.assertRaises(ValueError):
            validate_submission(records, output)

    def test_rejects_labeled_input_and_boolean_offset(self):
        with self.assertRaises(ValueError):
            validate_unlabeled([{"text": "咳嗽", "entities": [{"type": "sym"}]}])
        with self.assertRaises(ValueError):
            validate_submission([{"text": "咳嗽"}], [
                {"text": "咳嗽", "entities": [{"start_idx": False, "end_idx": 1, "type": "sym"}]}
            ])


if __name__ == "__main__":
    unittest.main()
