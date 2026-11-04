from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.history import (delete_conversation, get_conversation, list_conversations,
                         save_turn)


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.db = Path(self.temp.name) / "nested" / "history.sqlite3"

    def tearDown(self):
        self.temp.cleanup()

    def _result(self, answer="原文摘录 [1]", sources=None):
        return {"answer": answer, "status": "answered", "mode_used": "extractive",
                "sources": sources if sources is not None else [{"rank": 1, "document_id": "official",
                                                              "excerpt": "原文摘录"}]}

    def test_round_trip_two_turns_with_sources_and_metadata(self):
        first = save_turn("CMeEE 有几类？", self._result(), db_path=self.db,
                          knowledge_version="a1", top_k=3)
        second = save_turn("官方指标是什么？", self._result("Micro F1 [1]"),
                           conversation_id=first, db_path=self.db,
                           mode_requested="ollama", knowledge_version="a2", top_k=5)
        self.assertEqual(first, second)
        self.assertTrue(self.db.exists())
        record = get_conversation(first, db_path=self.db)
        self.assertEqual([t["question"] for t in record["turns"]],
                         ["CMeEE 有几类？", "官方指标是什么？"])
        self.assertEqual(record["turns"][1]["answer"], "Micro F1 [1]")
        self.assertEqual(record["turns"][0]["sources"][0]["document_id"], "official")
        self.assertEqual(record["turns"][1]["knowledge_version"], "a2")
        self.assertEqual(record["turns"][1]["mode_requested"], "ollama")
        self.assertEqual(record["turns"][1]["top_k"], 5)
        self.assertEqual(list_conversations(db_path=self.db)[0]["turn_count"], 2)

    def test_literal_search_delete_and_other_session_survives(self):
        one = save_turn("F1 = 0.62%?", self._result("正确回答"), db_path=self.db)
        other = save_turn("另一个问题", self._result("其他答案"), db_path=self.db)
        self.assertEqual([r["id"] for r in list_conversations("0.62%", db_path=self.db)], [one])
        self.assertEqual([r["id"] for r in list_conversations("其他答案", db_path=self.db)], [other])
        self.assertTrue(delete_conversation(one, db_path=self.db))
        self.assertIsNone(get_conversation(one, db_path=self.db))
        self.assertEqual(len(get_conversation(other, db_path=self.db)["turns"]), 1)
        self.assertFalse(delete_conversation(one, db_path=self.db))

    def test_deleted_browser_id_starts_fresh_and_invalid_id_is_rejected(self):
        old = save_turn("旧问题", self._result(), db_path=self.db)
        delete_conversation(old, db_path=self.db)
        new = save_turn("新问题", self._result(), conversation_id=old, db_path=self.db)
        self.assertNotEqual(old, new)
        with self.assertRaises(ValueError):
            save_turn("注入", self._result(), conversation_id="anything' OR 1=1", db_path=self.db)

    def test_refusal_is_saved_without_made_up_sources(self):
        result = {"answer": "没有证据", "status": "insufficient_evidence",
                  "mode_used": "none", "sources": []}
        cid = save_turn("官方测试成绩？", result, db_path=self.db)
        record = get_conversation(cid, db_path=self.db)
        self.assertEqual(record["turns"][0]["sources"], [])
        self.assertEqual(record["turns"][0]["status"], "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
