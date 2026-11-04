"""Run from project root: python -m scripts.check_review_api. Temporary user data only."""
from contextlib import contextmanager
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch
import httpx

TEXT='😀腹痛\r\n内科腹痛'

@contextmanager
def server(port=7868):
    root=Path.cwd()
    with TemporaryDirectory(prefix='cmeee_review_check_') as temporary:
        work=Path(temporary);shutil.copytree(root/'knowledge',work/'knowledge',ignore=shutil.ignore_patterns('uploads','user_manifest.json'))
        shutil.copy2(root/'outputs/rag_index.joblib',work/'index.joblib')
        env={'USER_DATA_LOCK':str(work/'data.lock'),'REVIEW_DB':str(work/'review.sqlite3'),
             'CHAT_HISTORY_DB':str(work/'chat.sqlite3'),'BATCH_DIR':str(work/'batches'),
             'BACKUP_DIR':str(work/'backups'),'KNOWLEDGE_DIR':str(work/'knowledge'),
             'RAG_INDEX':str(work/'index.joblib'),'GRADIO_TEMP_DIR':str(work/'gradio'),
             'MODEL_BACKEND':'candidate','CANDIDATE_MODEL':str(root/'outputs/candidate_baseline.joblib'),
             'GRADIO_ANALYTICS_ENABLED':'False','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
        with patch.dict(os.environ,env):
            from app.review_service import ReviewStore
            store=ReviewStore();task=store.add(TEXT,[],source={'fixture':'synthetic Unicode browser/API check'})
            output=(work/'server.log').open('w',encoding='utf-8')
            process=subprocess.Popen([sys.executable,'-u','-c',f"from app.demo import demo;demo.launch(server_name='127.0.0.1',server_port={port},inbrowser=False,show_error=True)"],cwd=root,env=os.environ.copy(),stdout=output,stderr=subprocess.STDOUT)
            base=f'http://127.0.0.1:{port}'
            try:
                with httpx.Client(timeout=5,trust_env=False) as client:
                    for _ in range(160):
                        if process.poll() is not None:raise RuntimeError((work/'server.log').read_text())
                        try:
                            if client.get(base+'/config').status_code==200:break
                        except httpx.HTTPError:pass
                        time.sleep(.25)
                    else:raise RuntimeError('Gradio startup timed out')
                yield base,store,task,work
            finally:
                process.terminate()
                try:process.wait(timeout=8)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                output.close()

def check():
    from gradio_client import Client,handle_file
    with server() as (base,store,task,work):
        client=Client(base,verbose=False)
        client.predict(handle_file(str(Path('examples/review_demo.json').resolve())),'all','all','all',api_name='/review_import')
        loaded=client.predict(task,'',api_name='/review_load')
        assert loaded[5]==TEXT.replace('\r\n','\n')
        original=store.get(task)
        spans=[]
        with httpx.Client(timeout=30,trust_env=False) as http:
            for index,span in [([2,4],(1,2)),([7,9],(7,8))]:
                response=http.post(base+'/gradio_api/run/review_select_text',json={'data':[None], 'session_hash':client.session_hash,
                    'event_data':{'index':index,'value':'腹痛','selected':True}})
                response.raise_for_status();body=response.json()
                assert 'error' not in body,body
                assert tuple(body['data'][:2])==span,body
                spans.append(body['data'][:2])
                result=client.predict(*span,'sym',api_name='/review_add')
                assert '未完成' not in result[4],result
            client.predict(1,2,'bod',api_name='/review_add')
            result=client.predict('2',5,6,'dep',api_name='/review_update')
            assert '内科' in result[3],result
            saved=client.predict('API 草稿',api_name='/review_save_draft')
            assert '草稿已保存' in saved[4]
            assert store.get(task)['status']=='pending'
            second=Client(base,verbose=False)
            second.predict('all','all','all',api_name='/review_refresh')
            second.predict(task,'API 草稿',api_name='/review_load')
            client.predict('API 第一页',api_name='/review_save')
            draft=second.predict('0',api_name='/review_delete')
            stale=second.predict('API 第二页',api_name='/review_save')
            assert '其他页面' in stale[4],stale
            assert store.get(task)['note']=='API 第一页'
            blocked=second.predict(task,'API 第二页',api_name='/review_load')
            assert '未保存' in blocked[4],blocked
            next_item=client.predict('API 第一页','all','all','all',api_name='/review_save_next')
            assert '已保存' in next_item[4] and next_item[5]!=loaded[5]
            assert store.get(task)['prediction']==original['prediction'] and store.get(task)['reference']==original['reference']
            exported=client.predict(api_name='/review_export')
            payload=json.loads(Path(exported[0]).read_text(encoding='utf-8'))
            assert payload['eligible_for_independent_test'] is False
            backup=client.predict(api_name='/create_ui')
            backup_file=handle_file(backup[0])
            inspected=client.predict(backup_file,api_name='/inspect_ui')
            assert '校验通过' in inspected[1],inspected
            restored=client.predict(backup_file,True,'',api_name='/restore_ui')
            assert '恢复完成' in restored[0],restored
            reset=client.predict(api_name='/reset')
            assert reset[5]=='' and len(reset)==13,reset
            routes={route:http.get(base+route).status_code for route in ['/','/config','/gradio_api/info']}
            assert all(v==200 for v in routes.values())
            config=http.get(base+'/config').json()
        return {'checked_at':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'python':platform.python_version(),
                'ui_tabs':sum(c['type']=='tabitem' for c in config['components']),'ui_events':len(config['dependencies']),
                'http_routes':routes,'utf16_crlf_original_spans':spans,'draft_save':True,'stale_window_rejected':True,
                'dirty_load_blocked':True,'save_next_pending':True,'originals_preserved':True,
                'non_independent_export':True,'backup_restore_with_clean_review':True,'restore_reset_callback_clears_editor':True,
                'fixtures':'Artificial demo records only; no real human review counted.'}

if __name__=='__main__':
    result=check()
    Path('reports/release_checks_phase6.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
