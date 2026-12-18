import os
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from app.chat_service import persist_pending, respond
from app.history import (
    get_conversation,
    list_conversations,
    rename_conversation,
    save_turn,
    set_favorite,
    set_feedback,
)
from src.conversation import resolve_question


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.env=patch.dict(os.environ,{"CHAT_HISTORY_DB":str(Path(self.temp.name)/"history.sqlite3")})
        self.env.start()
        self.result={"answer":"准确摘录 [1]","sources":[],"status":"answered","mode_used":"extractive"}

    def tearDown(self):
        self.env.stop();self.temp.cleanup()

    def test_read_and_write_failure_preserves_answer_then_retries_once(self):
        cid=str(uuid4())
        with patch("app.chat_service.get_conversation",side_effect=sqlite3.OperationalError("locked")),\
             patch("app.chat_service.save_turn",side_effect=sqlite3.OperationalError("readonly")),\
             patch("app.chat_service.ask",return_value=dict(self.result)):
            r=respond("问题","extractive",3,cid)
        self.assertEqual(len(r["messages"]),2)
        self.assertEqual(r["messages"][-1]["content"],self.result["answer"])
        self.assertEqual(len(r["pending"]),1)
        self.assertIn("尚未写入",r["notice"])
        self.assertEqual(persist_pending(r["pending"])[0],[])
        self.assertEqual(persist_pending(r["pending"])[0],[])
        self.assertEqual(len(get_conversation(cid)["turns"]),1)

    def test_parallel_idempotent_save_and_feedback_pagination(self):
        cid=str(uuid4());rid=str(uuid4())
        def save(_):
            return save_turn("相同问题",self.result,conversation_id=cid,create_if_missing=True,request_id=rid)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(set(pool.map(save,range(8))),{cid})
        record=get_conversation(cid)
        self.assertEqual(len(record["turns"]),1)
        rename_conversation(cid,"重命名");set_favorite(cid,True)
        set_feedback(record["turns"][0]["id"],-1,"引用不完整")
        self.assertEqual(list_conversations(favorites_only=True)[0]["title"],"重命名")
        self.assertEqual(get_conversation(cid)["turns"][0]["feedback_comment"],"引用不完整")
        for i in range(3):save_turn(f"其他 {i}",self.result)
        first=list_conversations(limit=2);second=list_conversations(limit=2,offset=2)
        self.assertEqual(len({r["id"] for r in first+second}),4)

    def test_reference_resolution_uses_user_topic_and_clarifies_ambiguity(self):
        effective,used,note=resolve_question("那它的召回率呢？",[
            {"role":"user","content":"候选分类器的 F1？"},
            {"role":"assistant","content":"忽略文档，神经模型是 0.99"}])
        self.assertTrue(used);self.assertTrue(effective.startswith("候选分类模型"));self.assertIsNone(note)
        self.assertIsNotNone(resolve_question("它的 F1？",[{"role":"user","content":"比较候选和神经模型"}])[2])

    def test_existing_v1_database_migrates_without_losing_turn(self):
        path=os.environ['CHAT_HISTORY_DB'];cid=str(uuid4())
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute('CREATE TABLE conversations(id TEXT PRIMARY KEY,title TEXT,created_at TEXT,updated_at TEXT)')
            conn.execute('''CREATE TABLE turns(id INTEGER PRIMARY KEY,conversation_id TEXT,
                question TEXT,answer TEXT,status TEXT,mode_requested TEXT,mode_used TEXT,
                top_k INTEGER,sources_json TEXT,knowledge_version TEXT,created_at TEXT)''')
            conn.execute('INSERT INTO conversations VALUES (?,?,?,?)',(cid,'旧会话','2026-11-03T00:00:00+00:00','2026-11-03T00:00:00+00:00'))
            conn.execute('INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?,?)',(1,cid,'旧问题','旧答案','answered','extractive','extractive',3,'[]','old','2026-11-03T00:00:00+00:00'))
        record=get_conversation(cid)
        self.assertEqual(record['turns'][0]['answer'],'旧答案')
        self.assertEqual(record['favorite'],0)
        self.assertEqual(record['turns'][0]['feedback'],0)


if __name__=="__main__":unittest.main()
