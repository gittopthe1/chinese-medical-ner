import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.evaluate_rag import evaluate
from src.rag import answer, load_index
from src.rag_index import build_index


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "facts.md").write_text(
            "项目使用九类中文医学实体。候选分类模型的验证集F1为0.4914。", encoding="utf-8")
        (self.root / "manifest.json").write_text(json.dumps({"documents": [{
            "id": "facts", "file": "facts.md", "title": "项目事实", "version": "1",
            "source_url": "", "updated_at": "2026-10-29",
        }]}), encoding="utf-8")
        self.path = self.root / "index.joblib"
        build_index(self.root, self.path, chunk_size=100, overlap=20)

    def tearDown(self):
        self.temp.cleanup()

    def test_grounded_answer_and_source(self):
        result = answer("候选分类模型的验证集F1是多少？", load_index(self.path, self.root))
        self.assertEqual(result["status"], "answered")
        self.assertIn("0.4914", result["answer"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual(result["sources"][0]["document_id"], "facts")

    def test_refuses_without_evidence_and_personal_advice(self):
        index = load_index(self.path, self.root)
        self.assertEqual(answer("火星推进器燃料是什么？", index)["status"], "insufficient_evidence")
        self.assertEqual(answer("我咳嗽该怎么办？", index)["status"], "refused_personal")

    def test_document_change_requires_reindex(self):
        (self.root / "facts.md").write_text("新的文档内容", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_index(self.path, self.root)

    def test_unavailable_local_generator_falls_back_to_evidence(self):
        with patch("src.rag._ollama_answer", side_effect=OSError("本地服务未启动")):
            result = answer("验证集F1是多少？", load_index(self.path, self.root), mode="ollama")
        self.assertEqual(result["mode_used"], "extractive")
        self.assertIn("[1]", result["answer"])
        self.assertIn("本地服务未启动", result["warning"])

    def test_manifest_cannot_read_outside_knowledge_dir(self):
        (self.root / "manifest.json").write_text(json.dumps({"documents": [{
            "id": "bad", "file": "../secret.txt", "title": "越界文档",
        }]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            build_index(self.root, self.path)

    def test_bundled_list_and_numeric_answers_have_exact_source_span(self):
        source_dir = Path(__file__).resolve().parents[1] / "knowledge"
        index = load_index(Path(__file__).resolve().parents[1] /
                           "outputs/rag_index.joblib", source_dir)
        content = (source_dir / "project_overview.md").read_text(encoding="utf-8").strip()
        result = answer("项目的九类实体有哪些？", index)
        self.assertIn("疾病 dis、临床表现 sym", result["answer"])
        self.assertIn("科室 dep", result["answer"])
        top = result["sources"][0]
        self.assertEqual(content[top["evidence_char_start"]:top["evidence_char_end"] + 1],
                         top["excerpt"])
        numeric = answer("候选分类模型的验证集F1是多少？", index)
        self.assertIn("0.4914", numeric["answer"])
        self.assertNotIn("0.5259", numeric["answer"])
        self.assertEqual(answer("候选分类模型的官方测试集F1是多少？", index)["status"],
                         "insufficient_evidence")

    def test_evaluator_verifies_exact_quote_not_only_citation_marker(self):
        index = load_index(self.path, self.root)
        summary = evaluate(index, self.root, [
            {"question": "候选分类模型的验证集F1是多少？",
             "expected_document_id": "facts", "expected_text": "0.4914"},
            {"question": "火星推进器燃料是什么？", "should_refuse": True},
        ])
        self.assertEqual([row["passed"] for row in summary["rows"]], [True, True])
        self.assertEqual(summary["exact_quote_grounding_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
