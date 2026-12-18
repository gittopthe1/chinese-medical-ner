import io
import json
import os
import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from app.backup_service import BackupManager
from app.batch_service import is_active, iter_batch, list_jobs, read_job, resume_job, retry_failed
from app.history import (
    get_conversation,
    list_conversations,
    rename_conversation,
    save_turn,
    set_favorite,
    set_feedback,
)
from app.knowledge import KnowledgeManager
from app.review_service import ReviewStore
from src.rag import answer, load_index
from src.rag_index import build_index
from src.user_state import journal_path

RESULT={'answer':'回答 [1]','status':'answered','mode_used':'extractive','sources':[{'excerpt':'原始证据','document_id':'source'}]}
def prediction(text):return {'entities':[]}

class UserDataTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name);kb=self.root/'knowledge';kb.mkdir()
        (kb/'base.md').write_text('本项目的训练集有 600 条记录。',encoding='utf-8')
        (kb/'manifest.json').write_text(json.dumps({'documents':[{'id':'base','file':'base.md','title':'原始说明'}]}),encoding='utf-8')
        self.env=patch.dict(os.environ,{'USER_DATA_LOCK':str(self.root/'.data.lock'),'KNOWLEDGE_DIR':str(kb),'RAG_INDEX':str(self.root/'index.joblib'),
            'RAG_EMBEDDING_DIR':str(self.root/'missing'),'RAG_RETRIEVAL':'lexical','CHAT_HISTORY_DB':str(self.root/'history.sqlite3'),
            'REVIEW_DB':str(self.root/'review.sqlite3'),'BATCH_DIR':str(self.root/'batches'),'BACKUP_DIR':str(self.root/'backups')})
        self.env.start();build_index(kb,self.root/'index.joblib');self.manager=BackupManager()
    def tearDown(self):self.env.stop();self.temp.cleanup()
    def seed(self):
        cid=save_turn('原问题',RESULT);set_favorite(cid,True);set_feedback(get_conversation(cid)['turns'][0]['id'],1,'保留反馈')
        upload=self.root/'new.md';upload.write_text('神经模型在验证集上的 F1 为 0.4914。',encoding='utf-8')
        doc=KnowledgeManager().import_document(upload,'上传的实验记录',version='1')
        store=ReviewStore();rid=store.add('腹痛',[],[{'text':'腹痛','type':'sym','start':0,'end':1}]);store.save(rid,[],'原备注')
        return cid,doc['id'],rid
    def mutate_archive(self,path,change):
        with ZipFile(path) as archive:files={n:archive.read(n) for n in archive.namelist()}
        change(files)
        output=self.root/(str(len(list(self.root.glob('changed*.zip'))))+'changed.zip')
        with ZipFile(output,'w',ZIP_DEFLATED) as archive:
            for name,data in files.items():archive.writestr(name,data)
        return output
    def test_full_round_trip_keeps_history_sources_review_and_documents(self):
        cid,doc_id,rid=self.seed();backup=self.manager.create();preview=self.manager.inspect(backup['path'])
        rename_conversation(cid,'修改后的标题');save_turn('新增问题',RESULT);KnowledgeManager().remove(doc_id);ReviewStore().save(rid,[],'修改后的备注')
        result=self.manager.restore(backup['path'],preview['sha256'],True)
        restored=get_conversation(cid);self.assertEqual(restored['title'],'原问题');self.assertEqual(restored['favorite'],1)
        self.assertEqual(restored['turns'][0]['sources'],RESULT['sources']);self.assertEqual(restored['turns'][0]['feedback_comment'],'保留反馈')
        self.assertEqual(len(list_conversations()),1);self.assertEqual(ReviewStore().get(rid)['note'],'原备注')
        self.assertEqual(len(KnowledgeManager().catalog()),2)
        self.assertIn('0.4914',answer('神经模型的 F1 是多少？',load_index(os.environ['RAG_INDEX'],os.environ['KNOWLEDGE_DIR']))['answer'])
        self.assertTrue(Path(result['automatic_backup']).exists());self.assertEqual(self.manager.inspect(result['automatic_backup'])['summary']['conversations'],2)
        with ZipFile(backup['path']) as z:self.assertFalse(any('model.pt' in n or n.endswith('.joblib') for n in z.namelist()))
    def test_modified_file_hash_and_changed_preview_are_rejected_without_mutation(self):
        cid,_,_=self.seed();backup=self.manager.create();preview=self.manager.inspect(backup['path'])
        broken=self.mutate_archive(backup['path'],lambda files:files.__setitem__('history.sqlite3',b'broken'))
        with self.assertRaises(ValueError):self.manager.restore(broken,preview['sha256'],True)
        with self.assertRaises(ValueError):self.manager.restore(backup['path'],'0'*64,True)
        self.assertEqual(get_conversation(cid)['title'],'原问题')
    def test_path_traversal_and_duplicate_members_are_rejected(self):
        backup=self.manager.create()
        def traversal(files):
            meta=json.loads(files['manifest.json']);meta['files']['../escape.txt']={'bytes':1,'sha256':sha256(b'x').hexdigest()}
            files['../escape.txt']=b'x';files['manifest.json']=json.dumps(meta).encode()
        bad=self.mutate_archive(backup['path'],traversal)
        with self.assertRaises(ValueError):self.manager.inspect(bad)
        duplicate=self.root/'duplicate.zip'
        with ZipFile(duplicate,'w') as z:z.writestr('manifest.json','{}');z.writestr('manifest.json','{}')
        with self.assertRaises(ValueError):self.manager.inspect(duplicate)
        self.assertFalse((self.root/'escape.txt').exists())
    def test_corrupt_database_with_matching_manifest_is_still_rejected(self):
        self.seed();backup=self.manager.create()
        def corrupt(files):
            files['review.sqlite3']=b'not SQLite';meta=json.loads(files['manifest.json']);meta['files']['review.sqlite3']={'bytes':len(files['review.sqlite3']),'sha256':sha256(files['review.sqlite3']).hexdigest()};files['manifest.json']=json.dumps(meta).encode()
        with self.assertRaises(ValueError):self.manager.inspect(self.mutate_archive(backup['path'],corrupt))
        self.assertEqual(len(list_conversations()),1)
    def test_mid_swap_failure_rolls_back_all_targets_and_keeps_safety_backup(self):
        cid,_,_=self.seed();backup=self.manager.create();preview=self.manager.inspect(backup['path']);rename_conversation(cid,'当前版本')
        original=os.replace;injected=[]
        def fail_once(source,target):
            if '.restore-new-' in str(source) and Path(target)==self.manager.review and not injected:
                injected.append(True);raise OSError('模拟第二个数据文件替换失败')
            return original(source,target)
        with patch('src.user_state.os.replace',side_effect=fail_once):
            with self.assertRaises(OSError):self.manager.restore(backup['path'],preview['sha256'],True)
        self.assertTrue(injected);self.assertEqual(get_conversation(cid)['title'],'当前版本');self.assertEqual(len(ReviewStore().list()),1)
        self.assertFalse(journal_path().exists());self.assertTrue(any(n.startswith('before_restore') for n in self.manager.list_saved()))
    def test_interrupted_restore_is_recovered_on_next_data_access(self):
        cid=save_turn('崩溃前的问题',RESULT);target=self.manager.history;old=target.with_name('.old');staged=target.with_name('.stage')
        os.replace(target,old);target.write_bytes(b'incomplete replacement');staged.write_bytes(b'incomplete staging')
        journal_path().write_text(json.dumps({'committed':False,'entries':[{'target':str(target),'old':str(old),'staged':str(staged),'existed':True}]}))
        self.assertEqual(get_conversation(cid)['title'],'崩溃前的问题');self.assertFalse(old.exists());self.assertFalse(staged.exists())
    def test_restore_blocks_active_task_and_restored_snapshot_can_resume(self):
        source=self.root/'input.txt';source.write_text('腹痛\n发热',encoding='utf-8')
        generator=iter_batch(source,infer_fn=prediction);initial=next(generator);job_id=initial['metadata']['job_id']
        backup=self.manager.create();preview=self.manager.inspect(backup['path'])
        with self.assertRaisesRegex(ValueError,'先取消'):self.manager.restore(backup['path'],preview['sha256'],True)
        generator.close();self.manager.restore(backup['path'],preview['sha256'],True)
        self.assertEqual(list_jobs()[0]['state'],'interrupted');self.assertTrue(list_jobs()[0]['can_resume'])
        final=list(resume_job(job_id,infer_fn=prediction))[-1];self.assertEqual(final['metadata']['processed'],2)
    def test_restore_requires_confirmation_and_saved_queue_check(self):
        backup=self.manager.create();preview=self.manager.inspect(backup['path'])
        with self.assertRaisesRegex(ValueError,'确认'):self.manager.restore(backup['path'],preview['sha256'],False)
        from app.backup_pages import restore_ui
        response=restore_ui(backup['path'],preview['sha256'],True,[{'question':'未保存'}]);self.assertFalse(response[2]);self.assertIn('未保存',response[0])

    def test_corrupt_current_database_is_preserved_raw_and_valid_backup_can_restore(self):
        cid,_,_=self.seed();backup=self.manager.create();preview=self.manager.inspect(backup['path'])
        self.manager.history.write_bytes(b'corrupted current database')
        result=self.manager.restore(backup['path'],preview['sha256'],True)
        self.assertTrue(result['automatic_backup_is_raw']);self.assertEqual(get_conversation(cid)['title'],'原问题')
        with ZipFile(result['automatic_backup']) as archive:
            self.assertEqual(archive.read('history.sqlite3'),b'corrupted current database')
            self.assertFalse(json.loads(archive.read('manifest.json'))['restorable'])
        with self.assertRaises(ValueError):self.manager.inspect(result['automatic_backup'])

    def test_staging_copy_failure_leaves_current_data_and_no_partial_staging(self):
        cid,_,_=self.seed();backup=self.manager.create();preview=self.manager.inspect(backup['path']);rename_conversation(cid,'当前状态')
        original=shutil.copyfile
        def fail_stage(source,target,*args,**kwargs):
            if '.restore-new-' in str(target):
                Path(target).write_bytes(b'partial');raise OSError('模拟磁盘写入失败')
            return original(source,target,*args,**kwargs)
        with patch('app.backup_service.shutil.copyfile',side_effect=fail_stage):
            with self.assertRaises(OSError):self.manager.restore(backup['path'],preview['sha256'],True)
        self.assertEqual(get_conversation(cid)['title'],'当前状态')
        self.assertFalse(list(self.root.glob('.*.restore-new-*')))

class DurableBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.env=patch.dict(os.environ,{'USER_DATA_LOCK':str(self.root/'.data.lock'),'BATCH_DIR':str(self.root/'batches')});self.env.start()
        self.source=self.root/'input.csv';self.source.write_text('id,text\nsame,腹痛\nsame,腹痛\nthird,发热\n',encoding='utf-8')
    def tearDown(self):self.env.stop();self.temp.cleanup()
    def test_cancel_then_resume_skips_completed_rows_and_keeps_duplicate_ids(self):
        calls=[]
        def infer(text):calls.append(text);return prediction(text)
        generator=iter_batch(self.source,infer_fn=infer,backend={'version':'A'});next(generator);partial=next(generator);generator.close()
        job=partial['metadata']['job_id'];self.assertEqual(list_jobs()[0]['state'],'cancelled')
        final=list(resume_job(job,infer_fn=infer,backend={'version':'A'}))[-1]
        self.assertEqual(calls,['腹痛','腹痛','发热']);self.assertEqual([r['id'] for r in final['records']],['same','same','third']);self.assertEqual(final['metadata']['attempts'],2)
    def test_model_change_refuses_resume_and_original_results_are_retained(self):
        generator=iter_batch(self.source,infer_fn=prediction,backend={'version':'A'});next(generator);partial=next(generator);generator.close()
        job=partial['metadata']['job_id'];before=read_job(job)[0]['records']
        with self.assertRaisesRegex(ValueError,'配置已变化'):list(resume_job(job,infer_fn=prediction,backend={'version':'B'}))
        self.assertEqual(read_job(job)[0]['records'],before)
    def test_retry_failed_creates_new_job_with_lineage_and_preserves_parent(self):
        def infer(text):
            if text=='发热':raise RuntimeError('失败')
            return prediction(text)
        original=list(iter_batch(self.source,infer_fn=infer))[-1];job=original['metadata']['job_id'];before=Path(original['path']).read_bytes()
        retried=list(retry_failed(job,infer_fn=prediction))[-1]
        self.assertNotEqual(retried['metadata']['job_id'],job);self.assertEqual(retried['metadata']['parent_job_id'],job)
        self.assertEqual(retried['records'][0]['source_row_index'],3);self.assertEqual(retried['records'][0]['status'],'empty');self.assertEqual(Path(original['path']).read_bytes(),before)
    def test_competing_worker_rejected_and_abandoned_running_job_is_visible(self):
        generator=iter_batch(self.source,infer_fn=prediction);initial=next(generator);job=initial['metadata']['job_id']
        self.assertTrue(is_active(job))
        with self.assertRaisesRegex(ValueError,'正在运行'):list(resume_job(job,infer_fn=prediction))
        generator.close();path=Path(initial['path']);payload=json.loads(path.read_text());payload['metadata']['state']='running';path.write_text(json.dumps(payload))
        self.assertEqual(list_jobs()[0]['state'],'interrupted');self.assertTrue(list_jobs()[0]['can_resume'])
    def test_legacy_partial_job_is_downloadable_but_not_resumable(self):
        original=list(iter_batch(self.source,infer_fn=prediction))[-1];job=original['metadata']['job_id'];Path(original['path']).with_name('input.json').unlink()
        self.assertFalse(list_jobs()[0]['can_resume'])
        with self.assertRaisesRegex(ValueError,'旧任务'):list(resume_job(job,infer_fn=prediction))
        from app.batch_service import export_job
        self.assertEqual(len(export_job(job)['records']),3)
    def test_bad_id_and_modified_input_are_rejected(self):
        with self.assertRaises(ValueError):read_job('../escape')
        generator=iter_batch(self.source,infer_fn=prediction);next(generator);partial=next(generator);generator.close()
        path=Path(partial['path']).with_name('input.json');data=json.loads(path.read_text());data['records'][0]['text']='篡改';path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'输入不一致'):list(resume_job(partial['metadata']['job_id'],infer_fn=prediction))

    def test_configuration_drift_during_inference_stops_without_persisting_mixed_result(self):
        with patch('app.batch_service.current_backend',side_effect=[(prediction,{'version':'A'}),(prediction,{'version':'A'}),(prediction,{'version':'B'})]):
            generator=iter_batch(self.source);initial=next(generator)
            with self.assertRaisesRegex(ValueError,'任务期间变化'):next(generator)
        payload,_=read_job(initial['metadata']['job_id'])
        self.assertEqual(payload['records'],[]);self.assertEqual(payload['metadata']['state'],'interrupted')

    def test_generator_can_move_between_worker_threads_and_releases_job_lock(self):
        from concurrent.futures import ThreadPoolExecutor
        generator=iter_batch(self.source,infer_fn=prediction)
        with ThreadPoolExecutor(max_workers=1) as first,ThreadPoolExecutor(max_workers=1) as second:
            initial=first.submit(next,generator).result()
            partial=second.submit(next,generator).result()
            second.submit(generator.close).result()
        self.assertFalse(is_active(initial['metadata']['job_id']))
        self.assertEqual(read_job(initial['metadata']['job_id'])[0]['metadata']['state'],'cancelled')
