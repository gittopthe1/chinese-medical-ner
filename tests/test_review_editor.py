import json
import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import review_editor as edit
from app.review_service import ReviewStore


def ent(text,kind='sym',a=0):
    return {'text':text,'type':kind,'start':a,'end':a+len(text)-1}

class ReviewEditorTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.root=Path(self.tmp.name)
        self.env=patch.dict(os.environ,{'USER_DATA_LOCK':str(self.root/'data.lock')});self.env.start()
        self.store=ReviewStore(self.root/'review.sqlite3')
        self.task=self.store.add('腹痛内科腹痛',[ent('腹痛')],[ent('内科','dep',2)])
        self.draft=edit.load(self.store,self.task)
    def tearDown(self):self.env.stop();self.tmp.cleanup()
    def test_new_proposal_starts_from_prediction_and_duplicate_retains_saved_draft(self):
        self.assertEqual(self.draft['entities'],[ent('腹痛')])
        self.store.save(self.task,[],mark_reviewed=False)
        same=self.store.add('腹痛内科腹痛',[ent('腹痛')],[ent('内科','dep',2)])
        self.assertEqual(same,self.task);self.assertEqual(self.store.get(same)['proposal'],[])
    def test_repeated_text_selection_uses_positions(self):
        self.assertEqual(edit.browser_span('腹痛内科腹痛',[4,6],'腹痛'),(4,5))
        with self.assertRaisesRegex(ValueError,'不一致'):edit.browser_span('腹痛内科腹痛',[2,4],'腹痛')
    def test_utf16_offsets_reject_split_surrogate(self):
        self.assertEqual(edit.browser_span('😀腹痛',[2,4],'腹痛'),(1,2))
        self.assertEqual(edit.browser_span('😀腹痛',[0,2],'😀'),(0,0))
        with self.assertRaises(ValueError):edit.browser_span('😀腹痛',[1,3],'腹')
    def test_crlf_and_cr_map_to_original_codepoints(self):
        text='😀腹痛\r\n内科腹痛'
        self.assertEqual(edit.display_mapping(text)[0],'😀腹痛\n内科腹痛')
        self.assertEqual(edit.browser_span(text,[7,9],'腹痛'),(7,8))
        self.assertEqual(edit.browser_span('甲\r\n乙\r丙',[0,5],'甲\n乙\n丙'),(0,5))
    def test_empty_whitespace_invalid_selection_rejected(self):
        for args in [([0,0],''),([1,0],''),([0,4],'腹痛内'),([0.0,2],'腹痛'),([True,2],'痛')]:
            with self.assertRaises(ValueError):edit.browser_span('腹痛内科',*args)
        with self.assertRaises(ValueError):edit.browser_span(' \n',[0,2],' \n')
    def test_numeric_boundaries_and_types_validated(self):
        self.assertEqual(edit.field_span('腹痛',0.0,1.0,'sym'),ent('腹痛'))
        for a,b,k in [(True,1,'sym'),(0,math.nan,'sym'),(0,math.inf,'sym'),(.2,1,'sym'),(-1,1,'sym'),(1,0,'sym'),(0,2,'sym'),(0,1,'other')]:
            with self.assertRaises(ValueError):edit.field_span('腹痛',a,b,k)
    def test_nested_entities_allowed_duplicate_rejected_without_mutation(self):
        result=edit.add(self.draft,0,1,'bod')
        self.assertEqual(len(result['entities']),2);self.assertEqual(len(self.draft['entities']),1)
        with self.assertRaisesRegex(ValueError,'重复'):edit.add(result,0,1,'sym')
        self.assertEqual(len(result['entities']),2)
    def test_update_delete_and_stale_selection(self):
        result=edit.update(self.draft,'0',2,3,'dep')
        self.assertEqual(result['entities'],[ent('内科','dep',2)])
        result=edit.delete(result,'0');self.assertEqual(result['entities'],[])
        with self.assertRaises(ValueError):edit.delete(result,'0')
        with self.assertRaises(ValueError):edit.update(self.draft,None,0,1,'sym')
    def test_undo_redo_and_branch(self):
        a=edit.add(self.draft,2,3,'dep');b=edit.undo(a)
        self.assertEqual(b['entities'],self.draft['entities'])
        self.assertEqual(edit.undo(b,True)['entities'],a['entities'])
        c=edit.add(b,4,5,'sym');self.assertEqual(c['redo'],[])
        with self.assertRaises(ValueError):edit.undo(c,True)
    def test_undo_limit_is_twenty(self):
        d=self.draft
        for i in range(30):d=edit.update(d,'0',0,1,'sym' if i%2 else 'bod')
        self.assertEqual(len(d['undo']),20)
        for _ in range(20):d=edit.undo(d)
        with self.assertRaises(ValueError):edit.undo(d)
    def test_json_import_and_original_source_seed(self):
        d=edit.import_json(self.draft,json.dumps({'entities':[ent('内科','dep',2)]}))
        self.assertEqual(d['entities'],self.draft['reference'])
        self.assertEqual(edit.seed(d,'prediction')['entities'],self.draft['prediction'])
        self.assertEqual(edit.seed(self.draft,'reference')['entities'],self.draft['reference'])
        with self.assertRaises(ValueError):edit.import_json(d,'[{"type":"sym"}]')
        missing=self.store.add('新例',[],None)
        with self.assertRaises(ValueError):edit.seed(edit.load(self.store,missing),'reference')
    def test_dirty_note_or_entities_block_navigation_until_explicit_discard(self):
        with self.assertRaisesRegex(ValueError,'未保存'):edit.load(self.store,self.task,self.draft,'新备注')
        d=edit.delete(self.draft,'0')
        with self.assertRaisesRegex(ValueError,'未保存'):edit.load(self.store,self.task,d,'')
        self.assertEqual(edit.load(self.store,self.task,d,'',True)['entities'],self.draft['entities'])
    def test_draft_and_reviewed_save_keep_originals_and_clear_undo(self):
        original=self.store.get(self.task);d=edit.add(self.draft,2,3,'dep')
        d=edit.save(self.store,d,'备注',False)
        self.assertEqual(d['status'],'pending');self.assertFalse(edit.dirty(d,'备注'));self.assertEqual(d['undo'],[])
        d=edit.save(self.store,d,'备注',True);saved=self.store.get(self.task)
        self.assertEqual(saved['status'],'reviewed');self.assertEqual(saved['prediction'],original['prediction'])
        self.assertEqual(saved['reference'],original['reference']);self.assertNotEqual(saved['revision'],original['revision'])
        with self.assertRaises(ValueError):self.store.save(self.task,[],mark_reviewed=1)
    def test_stale_window_save_preserves_local_draft_and_latest_database(self):
        second=edit.load(self.store,self.task);first=edit.save(self.store,self.draft,'第一页',False)
        second=edit.delete(second,'0')
        with self.assertRaisesRegex(ValueError,'其他页面'):edit.save(self.store,second,'第二页',True)
        self.assertTrue(edit.dirty(second,''));self.assertEqual(second['entities'],[])
        self.assertEqual(self.store.get(self.task)['note'],'第一页')
    def test_deleted_task_rejected(self):
        with self.store.connection() as db:db.execute('DELETE FROM review_tasks WHERE id=?',(self.task,))
        with self.assertRaisesRegex(ValueError,'不存在'):edit.save(self.store,self.draft)
    def test_summary_counts_records_once_export_remains_non_independent(self):
        other=self.store.add('发热咳嗽',[],[ent('发热'),ent('咳嗽','sym',2)])
        self.store.save(self.task,self.draft['entities'])
        s=self.store.summary();self.assertEqual((s['total'],s['pending'],s['reviewed']),(2,1,1))
        self.assertEqual(s['error_codes']['漏检'],2);self.assertEqual(s['kinds']['sym'],2)
        p=self.root/'export.json';self.store.export(p)
        result=json.loads(p.read_text());self.assertFalse(result['eligible_for_independent_test']);self.assertEqual(len(result['records']),1)

class ReviewDisplayTests(unittest.TestCase):
    def test_inclusive_endpoint_and_overlapping_highlight(self):
        from app.demo import highlight
        result=highlight({'text':'腹痛','entities':[ent('腹痛'),ent('腹','bod')]},False)
        self.assertIn('linear-gradient',result);self.assertIn('title="临床表现"',result)
        self.assertNotIn('<table>',result)
        self.assertIn('>腹痛</span>',highlight({'text':'腹痛','entities':[ent('腹痛')]},False))
    def test_html_escape_and_crlf_single_linebreak(self):
        from app.demo import highlight
        result=highlight({'text':'<甲>\r\n乙','entities':[]},False)
        self.assertIn('&lt;甲&gt;<br>乙',result);self.assertNotIn('\r',result);self.assertEqual(result.count('<br>'),1)

class ReviewSafetyTests(unittest.TestCase):
    def test_restore_blocks_dirty_review_before_backup_manager(self):
        from app.backup_pages import restore_ui
        d={'entities':[],'base_entities':[ent('腹痛')],'base_note':''}
        with patch('app.backup_pages.BackupManager') as manager:
            result=restore_ui(None,'hash',True,[],d,'')
        self.assertIn('未保存复核修改',result[0]);self.assertFalse(result[2]);manager.return_value.restore.assert_not_called()
    def test_next_lookup_failure_retains_successfully_committed_revision(self):
        from app.review_pages import save_and_next
        with TemporaryDirectory() as tmp:
            store=ReviewStore(Path(tmp)/'review.db');task=store.add('腹痛',[ent('腹痛')])
            draft=edit.load(store,task)
            with patch.object(store,'list',side_effect=OSError('模拟读取故障')):
                result,message,rows=save_and_next(store,draft,'已检查')
            self.assertIn('本项已保存',message);self.assertIsNone(rows)
            self.assertEqual(result['base_revision'],store.get(task)['revision']);self.assertEqual(result['status'],'reviewed')

if __name__=='__main__':unittest.main()
