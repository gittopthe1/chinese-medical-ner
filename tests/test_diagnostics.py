import builtins
from contextlib import closing
from importlib import metadata
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from src import diagnostics as doctor

class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'outputs').mkdir();(self.root/'outputs/candidate_baseline.joblib').write_bytes(b'synthetic fixture')
        (self.root/'outputs/rag_index.joblib').write_bytes(b'synthetic index fixture')
        self.env={'MODEL_BACKEND':'candidate','RAG_RETRIEVAL':'lexical','OPENAI_API_KEY':'NOT_FOR_DIAGNOSTIC_EXPORT'}
        versions={name:'.'.join(map(str,low)) for name,low,_ in doctor.DEPENDENCIES}
        self.versions=versions
        self.meta=patch.object(doctor.metadata,'version',side_effect=versions.__getitem__);self.meta.start()
        def worker(kind,root,env,timeout=45):
            if kind=='index':return {'ok':True,'documents':2,'passages':3,'retrieval':'lexical','model_dir':'models/bge-small-zh-v1.5'}
            if kind=='model':return {'ok':True,'backend':'candidate','device':'cpu','entities':1,'warnings':[]}
            return {'ok':True,'dimension':512}
        self.work=patch.object(doctor,'_worker_request',side_effect=worker);self.worker=self.work.start()
    def tearDown(self):self.work.stop();self.meta.stop();self.tmp.cleanup()
    def report(self,**kwargs):return doctor.collect(self.root,self.env,**kwargs)
    def row(self,report,code):return next(r for r in report['checks'] if r['id']==code)
    def neural(self):
        model=self.root/'outputs/best';model.mkdir()
        (model/'model.pt').write_bytes(b'not real neural weights')
        (model/'config.json').write_text('{"model_type":"bert"}')
        (model/'vocab.txt').write_text('[UNK]\n腹\n痛\n')
        self.env['MODEL_BACKEND']='neural'
        return model
    def test_healthy_baseline_keeps_secrets_out_of_export(self):
        report=self.report();self.assertTrue(report['ready']);self.assertTrue(report['startup_ready'])
        self.assertNotIn('NOT_FOR_DIAGNOSTIC_EXPORT',json.dumps(report))
        self.assertNotIn('OPENAI_API_KEY',json.dumps(report));self.assertEqual(report['settings']['selected_backend'],'candidate')
    def test_missing_dependency_identifies_current_environment_and_blocks_startup(self):
        def version(name):
            if name=='gradio':raise metadata.PackageNotFoundError(name)
            return self.versions[name]
        self.meta.stop()
        with patch.object(doctor.metadata,'version',side_effect=version):report=self.report()
        self.assertEqual(self.row(report,'dependency:gradio')['status'],'error');self.assertFalse(report['startup_ready'])
        self.assertIn('pip install',self.row(report,'dependency:gradio')['action']);self.worker.assert_not_called()
    def test_dependency_lower_and_upper_bounds_and_local_build_version(self):
        self.assertTrue(doctor._version_ok('2.6.0+cpu',(2,6),(3,)))
        self.assertFalse(doctor._version_ok('5.48.0',(5,49),(6,)))
        self.assertFalse(doctor._version_ok('6.0.0',(5,49),(6,)))
        self.versions['gradio']='6.0.0';self.assertFalse(self.report()['startup_ready'])
    def test_bootstrap_version_check_without_packaging(self):
        original=builtins.__import__
        def importer(name,*args,**kwargs):
            if name=='packaging.version':raise ImportError('fixture')
            return original(name,*args,**kwargs)
        with patch('builtins.__import__',side_effect=importer):
            self.assertTrue(doctor._version_ok('2.6.0+cpu',(2,6),(3,)))
            self.assertFalse(doctor._version_ok('6.0.0',(5,49),(6,)))
            self.assertIsNone(doctor._version_ok('unknown',(1,),(2,)))
    def test_auto_selection_matches_runtime_candidate_precedence(self):
        self.env['MODEL_BACKEND']='auto';self.assertEqual(self.report()['settings']['selected_backend'],'candidate')
        (self.root/'outputs/candidate_baseline.joblib').unlink()
        report=self.report();self.assertEqual(report['settings']['selected_backend'],'neural')
        self.assertEqual(self.row(report,'neural_weights')['status'],'error')
    def test_missing_neural_artifacts_give_modeldir_advice(self):
        self.env['MODEL_BACKEND']='neural';report=self.report()
        self.assertFalse(report['startup_ready']);self.assertIn('-ModelDir',self.row(report,'neural_weights')['action'])
        self.assertEqual(self.row(report,'neural_tokenizer')['status'],'error')
    def test_neural_files_are_not_claimed_as_successful_model_load(self):
        self.neural();report=self.report()
        self.assertEqual(self.row(report,'runtime_probe')['status'],'info')
        self.worker.side_effect=lambda *a,**k:{'ok':False,'error':'RuntimeError: state_dict shape mismatch'}
        report=self.report(probe=True)
        self.assertEqual(self.row(report,'model_load')['status'],'error');self.assertFalse(report['startup_ready'])
    def test_thresholds_reject_unknown_types_bool_and_nonfinite_numbers(self):
        self.neural();path=self.root/'thresholds.json';self.env['NER_THRESHOLDS']=str(path)
        for values in ({'sym':True},{'sym':float('nan')},{'unknown':0}):
            path.write_text(json.dumps({'units':'logit','thresholds':values}))
            self.assertEqual(self.row(self.report(),'thresholds')['status'],'error')
        path.write_text(json.dumps({'units':'logit','thresholds':{'sym':-.5}}))
        self.assertEqual(self.row(self.report(),'thresholds')['status'],'ok')
    def test_candidate_ignores_neural_threshold_file_with_warning(self):
        self.env['NER_THRESHOLDS']='missing.json';report=self.report()
        self.assertEqual(self.row(report,'thresholds')['status'],'warning');self.assertTrue(report['startup_ready'])
    def test_stale_or_damaged_index_is_reported_without_blocking_repair_page(self):
        self.worker.side_effect=lambda *a,**k:{'ok':False,'error':'知识文档已变化'}
        report=self.report();self.assertFalse(report['ready']);self.assertTrue(report['startup_ready'])
        self.assertIn('重新建立索引',self.row(report,'knowledge_index')['action'])
    def test_skip_index_is_explicit_and_does_not_deserialize_it(self):
        report=self.report(check_index=False)
        self.assertEqual(self.row(report,'knowledge_index')['status'],'info');self.worker.assert_not_called()
    def test_semantic_path_follows_actual_index_metadata_unless_explicit_override(self):
        old=self.worker.side_effect
        def worker(kind,*a,**k):
            if kind=='index':return {'ok':True,'documents':1,'passages':1,'retrieval':'hybrid','model_dir':'other_encoder'}
            return old(kind,*a,**k)
        self.env['RAG_RETRIEVAL']='auto';self.worker.side_effect=worker
        report=self.report();row=self.row(report,'semantic_files')
        self.assertIn(str(self.root/'other_encoder'),row['detail']);self.assertEqual(row['status'],'error')
        self.env['RAG_EMBEDDING_DIR']='explicit_encoder'
        self.assertIn(str(self.root/'explicit_encoder'),self.row(self.report(),'semantic_files')['detail'])
    def test_model_warning_is_visible_but_does_not_claim_corruption(self):
        old=self.worker.side_effect
        def worker(kind,*a,**k):
            if kind=='model':return {'ok':True,'backend':'candidate','device':'cpu','entities':1,'warnings':['scikit-learn versions differ']}
            return old(kind,*a,**k)
        self.worker.side_effect=worker;report=self.report(probe=True)
        self.assertEqual(self.row(report,'model_warnings')['status'],'warning');self.assertTrue(report['startup_ready'])
    def test_non_directory_storage_parent_is_reported(self):
        path=self.root/'file_parent';path.write_bytes(b'x');self.env['BACKUP_DIR']=str(path/'backups')
        report=self.report();self.assertEqual(self.row(report,'storage:BACKUP_DIR')['status'],'error')
    def test_healthy_sqlite_is_read_without_changing_content(self):
        path=self.root/'outputs/review.sqlite3'
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE review_tasks(id TEXT)')
            db.execute("INSERT INTO review_tasks VALUES('fixture')")
            db.commit()
        before=path.read_bytes();report=self.report()
        self.assertEqual(self.row(report,'database:REVIEW_DB')['status'],'ok');self.assertEqual(path.read_bytes(),before)
        self.assertNotIn('fixture',json.dumps(report))
    def test_corrupt_or_wrong_sqlite_can_still_open_recovery_page(self):
        path=self.root/'outputs/review.sqlite3';path.write_bytes(b'not sqlite')
        report=self.report();self.assertEqual(self.row(report,'database:REVIEW_DB')['status'],'error');self.assertTrue(report['startup_ready'])
        path.unlink()
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE unrelated(id TEXT)')
            db.commit()
        self.assertEqual(self.row(self.report(),'database:REVIEW_DB')['status'],'error')
    def test_readonly_database_is_identified(self):
        path=self.root/'outputs/review.sqlite3'
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE review_tasks(id TEXT)')
            db.commit()
        try:
            path.chmod(0o444);self.assertEqual(self.row(self.report(),'database:REVIEW_DB')['status'],'error')
        finally:path.chmod(0o644)
    def test_occupied_or_invalid_local_port_is_advisory(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));report=self.report(port=sock.getsockname()[1])
        self.assertEqual(self.row(report,'port')['status'],'warning');self.assertTrue(report['startup_ready'])
        self.assertEqual(self.row(self.report(port=65536),'port')['status'],'warning')
    def test_worker_timeout_is_bounded_and_includes_offline_settings(self):
        self.work.stop()
        with patch.object(doctor.subprocess,'run',side_effect=subprocess.TimeoutExpired('fixture',45)) as run:
            result=doctor._worker_request('model',self.root,{})
        self.assertTrue(result['timeout']);self.assertIn('45',result['error'])
        self.assertEqual(run.call_args.kwargs['env']['HF_HUB_OFFLINE'],'1')
    def test_report_write_failure_keeps_previous_file(self):
        path=self.root/'report.json';path.write_text('previous')
        with patch.object(doctor.os,'replace',side_effect=OSError('simulated write failure')):
            with self.assertRaises(OSError):doctor.save_report({'format':'fixture'},path)
        self.assertEqual(path.read_text(),'previous');self.assertEqual(list(self.root.glob('report.json.*.tmp')),[])

class DiagnosticWebTests(unittest.TestCase):
    def test_status_and_api_health_survive_corrupt_runtime_artifacts(self):
        from app import demo,api
        with patch.object(demo,'model_status',side_effect=RuntimeError('shape mismatch')),patch.object(demo,'load_index',side_effect=EOFError('truncated index')):
            status=demo.status_text()
        self.assertIn('环境检查',status);self.assertIn('重新建立索引',status)
        with patch.object(api,'model_status',side_effect=RuntimeError('shape mismatch')):
            self.assertEqual(api.health()['status'],'model_unavailable')
        with patch.object(api,'load_index',side_effect=EOFError('truncated index')):
            self.assertEqual(api.rag_health()['status'],'index_unavailable')
    def test_inference_runtime_error_is_503_and_bad_input_remains_422(self):
        from app.api import Request,predict,HTTPException
        for error,code in [(RuntimeError('bad weights'),503),(ValueError('empty text'),422)]:
            with patch('app.api.infer',side_effect=error):
                with self.assertRaises(HTTPException) as cm:predict(Request(text='腹痛'))
            self.assertEqual(cm.exception.status_code,code)
    def test_rag_corrupt_index_is_503_and_bad_question_remains_422(self):
        from app.api import RAGRequest,rag_query,HTTPException
        for error,code in [(EOFError('truncated index'),503),(ValueError('empty question'),422)]:
            with patch('app.api.ask',side_effect=error):
                with self.assertRaises(HTTPException) as cm:rag_query(RAGRequest(question='项目说明'))
            self.assertEqual(cm.exception.status_code,code)

if __name__=='__main__':unittest.main()
