import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.batch_service import iter_batch
from app.review_service import ReviewStore, import_review_file
from src.final_evaluation import freeze, verify


def ent(word,kind='sym',a=0):return {'text':word,'type':kind,'start':a,'end':a+len(word)-1}

class BatchReviewFinalTests(unittest.TestCase):
    def test_batch_duplicate_ids_formula_escape_and_error_rows_preserved(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.csv'
            with source.open('w',encoding='utf-8',newline='') as f:
                writer=csv.writer(f);writer.writerow(['id','text']);writer.writerows([['same','腹痛'],['same','腹痛'],['f','=SUM(A1)'],['e','失败']])
            def infer(text):
                if text=='失败':raise RuntimeError('模拟单行错误')
                return {'entities':[ent('腹痛')] if text=='腹痛' else []}
            result=list(iter_batch(source,infer_fn=infer,output_root=root/'jobs'))[-1]
            records=json.loads(Path(result['path']).read_text())['records'];self.assertEqual(len(records),4)
            self.assertEqual([r['row_index'] for r in records],[1,2,3,4]);self.assertEqual(records[2]['text'],'=SUM(A1)')
            self.assertEqual(records[-1]['status'],'error');self.assertIn("'=SUM(A1)",Path(result['files'][1]).read_text(encoding='utf-8-sig'))
            store=ReviewStore(root/'review.db');ids=import_review_file(result['path'],store)
            self.assertEqual(len(ids),3);self.assertEqual(len(store.list()),2)
    def test_cancellation_retains_completed_prefix(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.txt';source.write_text('腹痛\n发热\n',encoding='utf-8')
            generator=iter_batch(source,infer_fn=lambda t:{'entities':[ent(t)]},output_root=root/'jobs')
            next(generator);result=next(generator);generator.close()
            payload=json.loads(Path(result['path']).read_text());self.assertTrue(payload['metadata']['cancelled'])
            self.assertFalse(payload['metadata']['complete']);self.assertEqual(len(payload['records']),1)
    def test_review_proposal_preserves_original_and_rejects_invalid_spans(self):
        with TemporaryDirectory() as tmp:
            store=ReviewStore(Path(tmp)/'review.db');pred=[ent('内科','sym')];ref=[ent('内科','dep')]
            task=store.add('内科',pred,ref);original=store.get(task)
            self.assertIn('分类不一致',[e['code'] for e in original['error_info']])
            with self.assertRaises(ValueError):store.save(task,[ent('内科','dep',1)])
            saved=store.save(task,ref,'已人工核对演示文本')
            self.assertEqual(saved['prediction'],pred);self.assertEqual(saved['reference'],ref);self.assertEqual(saved['status'],'reviewed')
            out=Path(tmp)/'out.json';store.export(out);self.assertFalse(json.loads(out.read_text())['eligible_for_independent_test'])
    def test_final_freeze_overlap_unlabelled_and_hash_guards(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'model';model.mkdir();(model/'model.pt').write_bytes(b'test fixture');(model/'run.json').write_text('{}')
            def data(name,text,labels=True):
                path=root/name;path.write_text(json.dumps([{'text':text,'entities':[{'entity':text[:2],'type':'sym','start_idx':0,'end_idx':1}] if labels else []}],ensure_ascii=False),encoding='utf-8');return path
            train=data('train.json','ＡＢ 腹痛');dev=data('dev.json','发热旧样本');final=data('final.json','AB腹痛')
            args=([train,dev],model,root/'freeze.json','人工补充标注数据','双人核对')
            with self.assertRaisesRegex(ValueError,'重叠'):freeze(final,*args)
            final=data('final.json','腹痛新样本',False)
            with self.assertRaisesRegex(ValueError,'空标签'):freeze(final,*args)
            final=data('final.json','腹痛新样本');manifest=freeze(final,*args);self.assertTrue(verify(manifest))
            final.write_text('[]')
            with self.assertRaisesRegex(ValueError,'变化'):verify(manifest)
