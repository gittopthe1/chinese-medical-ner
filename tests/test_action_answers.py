import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.rag import answer, load_index
from src.rag_index import build_index, read_sources
from src.response_style import grounded_answer


class ActionAnswerTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'RAG_RETRIEVAL':'lexical'});self.env.start()
    def tearDown(self):
        self.env.stop();self.temp.cleanup()
    def index(self,text):
        (self.root/'guide.md').write_text(text,encoding='utf-8')
        (self.root/'manifest.json').write_text(json.dumps({'documents':[{'id':'different_guide','file':'guide.md','title':'本地操作说明'}]}),encoding='utf-8')
        return build_index(self.root,self.root/'index.joblib')
    def grounded(self,result):
        docs={d['id']:d['content'] for d in read_sources(self.root)}
        self.assertTrue(grounded_answer(result,docs))
    def test_known_save_failure_selects_recovery_and_warning(self):
        root=Path(__file__).resolve().parents[1]
        result=answer('回答已经出现但保存失败时如何处理？',load_index(root/'outputs/rag_index.joblib',root/'knowledge'))
        self.assertEqual(result['status'],'answered');self.assertIn('重试保存',result['answer'])
        self.assertIn('丢失',result['answer']);self.assertNotIn('导入失败',result['answer'])
        self.assertTrue(grounded_answer(result,{d['id']:d['content'] for d in read_sources(root/'knowledge')}))
    def test_import_failure_cannot_supply_chat_save_recovery(self):
        index=self.index('知识库导入失败时保留原知识库。')
        result=answer('聊天回答保存失败怎么处理？',index)
        self.assertEqual(result['status'],'insufficient_evidence');self.assertEqual(result['sources'],[])
    def test_save_failure_cannot_supply_import_or_review_failure(self):
        index=self.index('问答保存失败时，请保持页面打开并重试保存。\n\n复核页可以保存修订提案。')
        for question in ('知识库导入失败怎么办？','复核提案保存失败怎么办？'):
            self.assertEqual(answer(question,index)['status'],'insufficient_evidence')
    def test_new_source_instructions_are_used_instead_of_fixed_reply(self):
        index=self.index('知识库导入失败时保留原资料。\n\n会话写入失败时，请记录错误码并联系维护人员。')
        result=answer('会话写入失败后应该怎么处理？',index)
        self.assertIn('联系维护人员',result['answer']);self.assertNotIn('重试保存',result['answer']);self.grounded(result)
        self.index('知识库导入失败时保留原资料。\n\n会话写入失败时，请先检查磁盘剩余空间。')
        result=answer('会话写入失败后应该怎么处理？',load_index(self.root/'index.joblib',self.root))
        self.assertIn('磁盘剩余空间',result['answer']);self.assertNotIn('联系维护人员',result['answer']);self.grounded(result)
    def test_quote_preserves_semicolon_condition_and_inclusive_offsets(self):
        index=self.index('# 操作说明\n\n  会话保存失败时保持页面打开；页面关闭后未保存内容可能丢失。')
        result=answer('会话保存失败会不会丢失？',index)
        self.assertIn('；',result['answer']);self.grounded(result)
    def test_unspecified_or_multiple_save_targets_need_clarification(self):
        index=self.index('会话保存失败时可点重试保存。\n\n复核修订可保存。')
        for question in ('保存失败怎么办？','对话和复核的保存失败怎么办？'):
            result=answer(question,index);self.assertEqual(result['status'],'needs_clarification');self.assertEqual(result['sources'],[])
    def test_batch_cancellation_answer_keeps_export_and_partial_result(self):
        index=self.index('批量识别支持导出 JSON 与 CSV，取消时保留已完成结果。\n\n知识库移除后可以恢复内置资料。')
        result=answer('批量任务取消后还有什么结果？',index)
        self.assertIn('已完成',result['answer']);self.assertIn('JSON',result['answer']);self.grounded(result)
    def test_capability_question_is_not_misread_as_an_actual_failure(self):
        index=self.index('会话可以导出为 JSON 文件。')
        result=answer('能不能导出会话？',index)
        self.assertEqual(result['status'],'answered');self.assertIn('JSON',result['answer']);self.grounded(result)
    def test_empty_knowledge_has_no_built_in_recovery_answer(self):
        (self.root/'manifest.json').write_text('{"documents":[]}')
        index=build_index(self.root,self.root/'index.joblib')
        result=answer('对话保存失败怎么办？',index)
        self.assertEqual(result['status'],'insufficient_evidence');self.assertEqual(result['sources'],[])
    def test_other_target_in_same_paragraph_does_not_leak(self):
        index=self.index('对话导出为 JSON。复核提案保存失败时请检查备注长度。')
        self.assertEqual(answer('对话保存失败怎么办？',index)['status'],'insufficient_evidence')

    def test_edit_question_requires_a_predicate_about_requested_field(self):
        index=self.index('复核页显示原始预测、参考标签、漏检、多检、分类及边界差异；人工可以编辑修订提案和备注。保存修订不会改写原始预测或参考标签。')
        for question in ('保存复核提案会改写参考标签吗？','修订提案能修改原始预测吗？'):
            result=answer(question,index);self.assertIn('不会改写',result['answer']);self.grounded(result)
        index=self.index('参考标签可以修改。')
        result=answer('能修改参考标签吗？',index)
        self.assertIn('可以修改',result['answer']);self.grounded(result)

    def test_local_delete_evidence_cannot_claim_cloud_recovery(self):
        index=self.index('会话可以删除，也可导出为 JSON。')
        self.assertEqual(answer('删除会话后能从云端恢复吗？',index)['status'],'insufficient_evidence')

    def test_cancel_outcome_does_not_select_another_workflows_prerequisite(self):
        index=self.index('开始恢复前应先停止正在运行的批量任务。\n\n批量识别可导出 JSON，取消时保留已完成结果。')
        result=answer('批量任务取消后还有什么结果？',index)
        self.assertIn('保留已完成结果',result['answer']);self.assertNotIn('恢复前',result['answer']);self.grounded(result)
