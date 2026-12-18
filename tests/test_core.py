import unittest

from src.data import align, inspect, validate_record, window_records
from src.evaluate_hybrid import evaluate as evaluate_department_routing
from src.metrics import score
from src.ner_fusion import add_candidate_departments


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "text": "呼吸肌麻痹",
            "entities": [
                {"type": "bod", "start_idx": 0, "end_idx": 2, "entity": "呼吸肌"},
                {"type": "sym", "start_idx": 0, "end_idx": 4, "entity": "呼吸肌麻痹"},
            ],
        }

    def test_overlap_preserved_and_aligned(self):
        self.assertEqual(inspect([self.record])["overlapping_pairs"], 1)
        windows = window_records([self.record], size=8, overlap=2)
        self.assertEqual(len(windows[0]["entities"]), 2)
        offsets = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 0)]
        spans = align(self.record, offsets)
        self.assertEqual(len(spans), 2)
        self.assertEqual({(a, b) for _, a, b in spans}, {(1, 3), (1, 5)})

    def test_bad_offset_rejected(self):
        invalid = dict(self.record)
        invalid["entities"] = [dict(self.record["entities"][0], end_idx=3)]
        with self.assertRaises(ValueError):
            validate_record(invalid)

    def test_entity_crossing_window_rejected(self):
        with self.assertRaises(ValueError):
            window_records([self.record], size=3, overlap=1)

    def test_exact_match_counts_type_and_boundaries(self):
        gold = [[("bod", 0, 2), ("sym", 0, 4)]]
        predicted = [[("bod", 0, 2), ("sym", 0, 3)]]
        metric = score(gold, predicted)["micro"]
        self.assertEqual((metric["tp"], metric["gold"], metric["pred"]), (1, 2, 2))
        self.assertEqual(metric["f1"], 0.5)

    def test_experimental_department_fusion_preserves_other_neural_entities(self):
        neural = {"text": "腹痛就诊", "entities": [
            {"text": "腹痛", "type": "sym", "start": 0, "end": 1},
            {"text": "就诊", "type": "dep", "start": 2, "end": 3},
        ]}
        candidate = {"text": "腹痛就诊", "entities": [
            {"text": "腹痛", "type": "sym", "start": 0, "end": 1},
            {"text": "就诊", "type": "dep", "start": 2, "end": 3},
            {"text": "腹痛", "type": "dep", "start": 0, "end": 1},
        ]}
        fused = add_candidate_departments(neural, candidate)
        self.assertEqual([(e["type"], e["start"], e["end"]) for e in fused["entities"]],
                         [("dep", 0, 1), ("sym", 0, 1), ("dep", 2, 3)])
        with self.assertRaises(ValueError):
            add_candidate_departments(neural, {"text": "别的文本", "entities": []})

    def test_department_routing_uses_exact_spans(self):
        dev = [{"text": "腹痛在内科", "entities": [
            {"entity": "腹痛", "type": "sym", "start_idx": 0, "end_idx": 1},
            {"entity": "内科", "type": "dep", "start_idx": 3, "end_idx": 4},
        ]}]
        c = [{("dep", 3, 4), ("sym", 0, 0)}]
        n = [{("sym", 0, 1)}]
        metrics = evaluate_department_routing(dev, c, n)
        self.assertEqual(metrics["candidate_dep_added_to_neural"]["micro"]["f1"], 1.0)
        self.assertEqual(metrics["candidate"]["micro"]["tp"], 1)


if __name__ == "__main__":
    unittest.main()

