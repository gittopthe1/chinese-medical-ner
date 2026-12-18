import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.knowledge import KnowledgeManager
from src.rag import answer, load_index
from src.rag_index import build_index, read_sources
from src.response_style import compose, grounded_answer


class KnowledgeStyleTests(unittest.TestCase):
    def fixture(self,root):
        root=Path(root);kb=root/'knowledge';kb.mkdir();(kb/'base.md').write_text('演示资料：模型仅供学习。',encoding='utf-8')
        (kb/'manifest.json').write_text(json.dumps({'documents':[{'id':'base','file':'base.md','title':'原始资料'}]}),encoding='utf-8')
        index=root/'index.joblib';build_index(kb,index)
        return KnowledgeManager(kb,index,semantic_model=root/'missing')
    def test_import_duplicate_remove_empty_and_restore(self):
        with TemporaryDirectory() as tmp:
            manager=self.fixture(tmp);upload=Path(tmp)/'note.txt';upload.write_text('新增资料：可以导出 JSON。',encoding='utf-8')
            item=manager.import_document(upload,'新增资料',version='1');self.assertFalse(item['duplicate'])
            self.assertTrue(manager.import_document(upload,'重复')['duplicate']);self.assertEqual(len(read_sources(manager.root)),2)
            manager.remove(item['id']);manager.remove('base')
            index=load_index(manager.index,manager.root);self.assertEqual(index['passages'],[])
            self.assertEqual(answer('有哪些资料？',index)['status'],'insufficient_evidence')
            manager.restore_builtin('base');self.assertEqual(len(read_sources(manager.root)),1)
    def test_failed_publish_rolls_back_documents_and_index(self):
        with TemporaryDirectory() as tmp:
            manager=self.fixture(tmp);before=manager.index.read_bytes();upload=Path(tmp)/'note.md';upload.write_text('新增知识内容。',encoding='utf-8')
            with patch('app.knowledge.build_index',side_effect=RuntimeError('模拟失败')):
                with self.assertRaises(RuntimeError):manager.import_document(upload,'资料')
            self.assertEqual(before,manager.index.read_bytes());self.assertFalse(manager.overlay.exists())
            self.assertFalse(list((manager.root/'uploads').glob('*')))
            bad=Path(tmp)/'bad.exe';bad.write_text('x')
            with self.assertRaises(ValueError):manager.preview(bad)
    def test_uploaded_dataset_counts_are_not_hardcoded(self):
        with TemporaryDirectory() as tmp:
            manager=self.fixture(tmp);upload=Path(tmp)/'data.md';upload.write_text('训练集有 600 条文本，验证集有 80 条文本。',encoding='utf-8')
            manager.import_document(upload,'新数据集记录')
            result=answer('验证集有多少条样本？',load_index(manager.index,manager.root))
            self.assertEqual(result['status'],'answered');self.assertIn('80',result['answer'])
    def test_metric_template_is_exactly_reproducible_and_tamper_detected(self):
        quote='神经模型在验证集上的 Precision 为 0.5811，F1 为 0.4914。';question='神经模型的 F1 是多少？'
        phrasing=compose(question,quote);self.assertEqual(phrasing['claim'],{'metric':'F1','value':'0.4914'})
        self.assertNotIn('0.5811',phrasing['answer'])
        result={'question':question,'answer':phrasing['answer'],'answer_style':phrasing['style'],'answer_claim':phrasing['claim'],
                'sources':[{'document_id':'d','evidence_char_start':0,'evidence_char_end':len(quote)-1,'excerpt':quote}]}
        self.assertTrue(grounded_answer(result,{'d':quote}))
        result['answer']=result['answer'].replace('0.4914','0.9999');self.assertFalse(grounded_answer(result,{'d':quote}))
        self.assertEqual(compose(question,'F1 为 0.9，F1 为 0.8。')['style'],'source_excerpt')
