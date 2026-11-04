"""Parse/execute launcher branches using PowerShell on Linux; this is not Windows QA.

Use --pwsh /path/to/pwsh. The fixture reuses local model files, skips pip writes
and records the final app-launch command instead of leaving a server running.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

def check(pwsh):
    if os.name=='nt':raise RuntimeError('This harness uses a POSIX shim; run real Windows QA separately.')
    root=Path.cwd()
    with TemporaryDirectory(prefix='cmeee_launcher_') as temp:
        work=Path(temp);fixture=work/'中文 源码'/'medical-entity-extraction';fixture.parent.mkdir()
        shutil.copytree(root,fixture,ignore=shutil.ignore_patterns('outputs','models','data','reports','.venv','__pycache__','uploads','user_manifest.json'))
        (fixture/'outputs').mkdir();(fixture/'models').symlink_to(root/'models',target_is_directory=True)
        for name in ('candidate_baseline.joblib','rag_index.joblib'):shutil.copy2(root/'outputs'/name,fixture/'outputs'/name)
        (fixture/'outputs/personal.txt').write_text('preserve my data',encoding='utf-8')
        uploads=fixture/'knowledge/uploads';uploads.mkdir();(uploads/'personal.txt').write_text('preserve my uploaded text',encoding='utf-8')
        log=work/'commands.jsonl';scripts=fixture/'.venv/Scripts';scripts.mkdir(parents=True)
        wrapper=scripts/'python.exe'
        wrapper.write_text('#!'+sys.executable+'\n'+
            'import json,os,sys\nargs=sys.argv[1:]\n'+
            'with open(os.environ["CME_LAUNCH_CHECK_LOG"],"a",encoding="utf-8") as f:\n'+
            ' f.write(json.dumps({"args":args,"backend":os.environ.get("MODEL_BACKEND"),"port":os.environ.get("GRADIO_SERVER_PORT")})+"\\n")\n'+
            'if args[:3]==["-m","pip","install"] or args[:2]==["-m","app.demo"]:raise SystemExit(0)\n'+
            'os.execv('+repr(sys.executable)+',['+repr(sys.executable)+',*args])\n',encoding='utf-8')
        wrapper.chmod(0o755)
        parser=work/'parse.ps1'
        parser.write_text('param([string]$Target)\n$tokens=$null;$issues=$null\n[System.Management.Automation.Language.Parser]::ParseFile($Target,[ref]$tokens,[ref]$issues)|Out-Null\nif($issues.Count){$issues|ConvertTo-Json;exit 1}\n$PSVersionTable.PSVersion.ToString()\n')
        syntax=subprocess.run([pwsh,'-NoLogo','-NoProfile','-File',str(parser),str(fixture/'start_windows.ps1')],capture_output=True,encoding='utf-8',timeout=15)
        assert syntax.returncode==0,syntax.stdout+syntax.stderr
        env=dict(os.environ)
        for name in ('MODEL_BACKEND','MODEL_DIR','CANDIDATE_MODEL','RAG_INDEX','KNOWLEDGE_DIR','RAG_EMBEDDING_DIR','RAG_RETRIEVAL','CHAT_HISTORY_DB','REVIEW_DB','USER_DATA_LOCK','BACKUP_DIR','BATCH_DIR','NER_THRESHOLDS','GRADIO_SERVER_PORT'):env.pop(name,None)
        env['CME_LAUNCH_CHECK_LOG']=str(log);env['GRADIO_ANALYTICS_ENABLED']='False';env['OMP_NUM_THREADS']='2';env['MKL_NUM_THREADS']='2'
        def run(*args):
            log.write_text('')
            result=subprocess.run([pwsh,'-NoLogo','-NoProfile','-File',str(fixture/'start_windows.ps1'),*args],cwd=fixture,env=env,capture_output=True,encoding='utf-8',errors='replace',timeout=60)
            commands=[json.loads(line) for line in log.read_text().splitlines()]
            return result,commands
        only,commands=run('-Backend','candidate','-CheckOnly')
        assert only.returncode==0,only.stdout+only.stderr
        assert not any(c['args'][:2] in (['-m','pip'],['-m','src.rag_index'],['-m','app.demo']) for c in commands)
        normal,commands=run('-Backend','candidate','-Port','7879')
        assert normal.returncode==0,normal.stdout+normal.stderr
        assert any(c['args'][:2]==['-m','src.rag_index'] for c in commands)
        assert any(c['args'][:2]==['-m','app.demo'] and c['port']=='7879' and c['backend']=='candidate' for c in commands)
        missing,commands=run('-Backend','neural','-ModelDir',str(fixture/'missing best'))
        assert missing.returncode==1 and not any(c['args'][:2]==['-m','app.demo'] for c in commands)
        assert 'model.pt' in missing.stdout and '-ModelDir' in missing.stdout
        for name in ('first','second'):
            model=work/name/'best';model.mkdir(parents=True);(model/'model.pt').write_bytes(b'fixture');(model/'config.json').write_text('{}')
        ambiguous,commands=run('-Backend','neural')
        assert ambiguous.returncode==1 and 'Several neural model directories' in ambiguous.stdout
        assert not any(c['args'][:2]==['-m','app.demo'] for c in commands)
        assert (fixture/'outputs/personal.txt').read_text()=='preserve my data'
        assert (uploads/'personal.txt').read_text()=='preserve my uploaded text'
    return {'checked_at':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),
        'powershell':syntax.stdout.strip(),'syntax_parsed':True,'candidate_check_only_no_install_or_rebuild':True,
        'candidate_startup_flow':True,'missing_neural_stops_before_page':True,'ambiguous_neural_requires_path':True,
        'port_forwarded':True,'personal_files_preserved':True,'windows_tested':False,
        'limits':'Executed on Linux with a POSIX Python shim; pip installation and final app server were intercepted. Not Windows 5.1 or Windows desktop verification.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pwsh',required=True);args=parser.parse_args()
    result=check(args.pwsh)
    Path('reports/launcher_phase7.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
