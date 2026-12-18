import unittest
from pathlib import Path

from src.rag import answer, answer_with_context, load_index


class MetricContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.index=load_index(root/'outputs/rag_index.joblib',root/'knowledge')

    def test_accuracy_cannot_be_substituted_with_precision(self):
        self.assertEqual(answer('神经模型的准确率是多少？',self.index)['status'],'insufficient_evidence')
        self.assertIn('0.6431',answer('神经模型的精确率是多少？',self.index)['answer'])
        self.assertEqual(answer('候选模型的测试集 Precision 是多少？',self.index)['status'],'insufficient_evidence')

    def test_followup_retrieves_current_documents_and_ambiguous_topic_clarifies(self):
        r=answer_with_context('那它的召回率呢？',self.index,history=[{'role':'user','content':'候选模型的 F1？'}])
        self.assertTrue(r['context_used']);self.assertIn('0.4257',r['answer'])
        ambiguous=answer_with_context('它的 F1？',self.index,history=[{'role':'user','content':'候选模型和神经模型'}])
        self.assertEqual(ambiguous['status'],'needs_clarification');self.assertEqual(ambiguous['sources'],[])

    def test_retired_v1_paraphrases(self):
        self.assertIn('0.6054',answer('神经模型在验证数据中找全了多少比例的实体？',self.index)['answer'])
        self.assertIn('JSON',answer('能把某次对话另存成什么格式？',self.index)['answer'])

    def test_retired_v2_scope_and_unknown_parameter_refuse(self):
        for q in ('这次模型在外部医院的召回率是多少？','文档记录的模型参数量精确到个位是多少？'):
            self.assertEqual(answer(q,self.index)['status'],'insufficient_evidence')

    def test_retired_v2_metric_definitions_and_dataset(self):
        result=answer('请解释精确率与召回率各自除以什么。',self.index)
        self.assertIn('TP/(TP+FP)',result['answer']);self.assertIn('TP/(TP+FN)',result['answer'])
        result=answer('准确率能不能直接当作查准率使用？',self.index)
        self.assertIn('Accuracy',result['answer']);self.assertIn('Precision',result['answer'])
        self.assertIn('5000',answer('验证资料有五千条还是一万五千条？',self.index)['answer'])


if __name__=='__main__':unittest.main()
