"""Exercise real diagnostic APIs, report download and browser failure guidance."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import httpx
from gradio_client import Client
from playwright.sync_api import sync_playwright,expect
from .check_review_api import server

def check():
    output=Path(os.environ.get('REVIEW_TEST_OUTPUT','outputs/environment_browser_check'));output.mkdir(parents=True,exist_ok=True)
    errors=[]
    with TemporaryDirectory(prefix='cmeee_bootstrap_check_') as temp:
        target=Path(temp)/'environment.json'
        result=subprocess.run([sys.executable,'-S','-m','src.diagnostics','--output',str(target)],cwd=Path.cwd(),capture_output=True,encoding='utf-8',timeout=15)
        bootstrap=json.loads(target.read_text(encoding='utf-8'))
        assert result.returncode==1 and any(c['id']=='dependency:gradio' and c['status']=='error' for c in bootstrap['checks'])
        assert 'Traceback' not in result.stderr
    with patch.dict(os.environ,{'OPENAI_API_KEY':'CME_DIAGNOSTIC_TEST_SECRET'}),server(7870) as (base,store,task,work):
        client=Client(base,verbose=False)
        result=client.predict(True,api_name='/check_environment')
        assert '0 项需处理' in result[0],result
        saved=client.predict(api_name='/export_diagnostics')
        report=json.loads(Path(saved).read_text(encoding='utf-8'))
        assert report['probe'] and report['ready']
        rows={r['id']:r for r in report['checks']}
        assert rows['model_load']['status']=='ok' and rows['semantic_load']['status']=='ok'
        assert 'CME_DIAGNOSTIC_TEST_SECRET' not in json.dumps(report)
        with httpx.Client(timeout=10,trust_env=False) as http:
            config=http.get(base+'/config').json()
            routes={route:http.get(base+route).status_code for route in ['/','/config','/gradio_api/info']}
            assert all(code==200 for code in routes.values())
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
            page=browser.new_page(viewport={'width':1440,'height':1100},locale='zh-CN')
            page.on('pageerror',lambda error:errors.append(str(error)))
            try:
                page.goto(base,wait_until='domcontentloaded')
                page.get_by_text('运行状态',exact=True).click()
                page.get_by_text('环境检查与故障处理',exact=True).click()
                page.locator('#diagnostic-run').click()
                expect(page.locator('#diagnostic-summary')).to_contain_text('本次为基础检查',timeout=60000)
                expect(page.locator('#diagnostic-summary')).to_contain_text('0 项需处理')
                expect(page.locator('#diagnostic-table')).to_contain_text('知识索引')
                page.locator('#diagnostic-export').click()
                expect(page.locator('#diagnostic-download a[download]')).to_be_visible(timeout=30000)
                path=page.locator('#diagnostic-download a[download]').get_attribute('href')
                with httpx.Client(timeout=10,trust_env=False) as http:
                    downloaded=http.get(base+path if path.startswith('/') else path)
                    assert downloaded.status_code==200
                    assert downloaded.json()['format']=='cmeee-environment-v1'
                page.locator('#diagnostic-table').scroll_into_view_if_needed()
                page.screenshot(path=str(output/'environment_healthy.png'),full_page=True)
                (work/'index.joblib').unlink()
                page.locator('#diagnostic-run').click()
                expect(page.locator('#diagnostic-summary')).to_contain_text('1 项需处理',timeout=60000)
                expect(page.locator('#diagnostic-table')).to_contain_text('索引不存在')
                expect(page.locator('#diagnostic-table')).to_contain_text('重新建立索引')
                expect(page.locator('#diagnostic-download a[download]')).to_have_count(0)
                assert not errors,errors
                browser_version=browser.version
            except Exception:
                page.screenshot(path=str(output/'environment_failure.png'),full_page=True)
                raise
            finally:browser.close()
    return {'checked_at':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'python':platform.python_version(),
        'browser':'Chromium '+browser_version,'viewport':[1440,1100],
        'tabs':sum(c['type']=='tabitem' for c in config['components']),'events':len(config['dependencies']),
        'http_routes':routes,'bootstrap_without_site_packages':True,'actual_candidate_inference':True,
        'actual_local_bge_encoding':True,'diagnostic_api_and_export':True,'browser_basic_check':True,
        'browser_report_download':True,'browser_missing_index_guidance':True,'new_check_clears_old_download':True,
        'secret_excluded':True,'javascript_errors':errors,'windows_tested':False}

if __name__=='__main__':
    result=check()
    Path('reports/environment_ui_phase7.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
