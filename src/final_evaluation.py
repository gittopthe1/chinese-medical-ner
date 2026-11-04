"""Freeze a genuinely new labelled set, verify provenance hashes, evaluate once."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from filelock import FileLock
from .data import load_records,validate_record

def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def normalized(text):return re.sub(r'\s+','',unicodedata.normalize('NFKC',text))
def stamp(path):
    path=Path(path).resolve();return {'path':str(path),'sha256':digest(path)}
def create_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
def freeze(final_path,used_paths,model_dir,manifest_path,source_url,annotation_note,threshold_file=None):
    used=[Path(p).resolve() for p in used_paths]
    if len(set(used))<2:raise ValueError('至少提供两个不同的已用数据文件（训练集和验证集）')
    if not str(source_url).strip() or not str(annotation_note).strip():raise ValueError('必须记录数据来源和标注说明')
    records=load_records(final_path)
    if not records:raise ValueError('最终集不能为空')
    texts=set();entities=0
    for row in records:
        entities+=len(validate_record(row));text=normalized(row['text'])
        if not text or text in texts:raise ValueError('最终集含重复或空文本')
        texts.add(text)
    if entities==0:raise ValueError('全为空标签，不能当作已标注最终测试集')
    for path in used:
        if any(normalized(row['text']) in texts for row in load_records(path)):raise ValueError('最终集与已用数据存在规范化文本重叠')
    model=Path(model_dir).resolve()
    if not (model/'model.pt').is_file() or not (model/'run.json').is_file():raise ValueError('模型目录缺少 model.pt 或 run.json')
    assets=[stamp(f) for f in sorted(model.rglob('*')) if f.is_file() and f.suffix in ('.pt','.json','.txt','.safetensors') and f.name!='dev_predictions.json']
    threshold=stamp(threshold_file) if threshold_file else None
    if threshold:
        data=json.loads(Path(threshold['path']).read_text(encoding='utf-8'))
        if data.get('units')!='logit' or not isinstance(data.get('thresholds'),dict):raise ValueError('阈值须为 logit 配置')
    manifest={'format':'cmeee-final-freeze-v1','created_at':datetime.now(timezone.utc).isoformat(),
        'final':stamp(final_path),'used':[stamp(f) for f in used],'model_dir':str(model),'model_assets':assets,'thresholds':threshold,
        'source':str(source_url),'annotation_note':str(annotation_note),'records':len(records),'entities':entities,
        'independence_status':'no normalized-text overlap with supplied used sets; provenance requires human verification',
        'evaluated_at':None}
    create_json(manifest_path,manifest);return manifest

def verify(manifest):
    if manifest.get('format')!='cmeee-final-freeze-v1':raise ValueError('冻结清单格式错误')
    for item in [manifest['final'],*manifest['used'],*manifest['model_assets']]+([manifest['thresholds']] if manifest.get('thresholds') else []):
        if digest(item['path'])!=item['sha256']:raise ValueError('冻结后文件发生变化：'+item['path'])
    return True

def evaluate(manifest_path,output):
    manifest_path=Path(manifest_path);output=Path(output)
    with FileLock(str(manifest_path.resolve())+'.lock',timeout=30):
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('evaluated_at') or output.exists():raise ValueError('最终评测已经运行或输出已存在；不得覆盖后反复调参')
        verify(manifest)
        import torch
        from transformers import AutoTokenizer
        from .model import load_model
        from .pipeline import encode_records,merge_predictions
        from .metrics import score
        records=load_records(manifest['final']['path']);model_dir=manifest['model_dir']
        settings=json.loads(Path(model_dir,'run.json').read_text(encoding='utf-8'))
        tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True)
        device=torch.device('cpu');model=load_model(model_dir,device)
        threshold=0.
        if manifest.get('thresholds'):threshold=json.loads(Path(manifest['thresholds']['path']).read_text(encoding='utf-8'))['thresholds']
        predictions=[]
        for base in range(0,len(records),64):
            block=records[base:base+64]
            prepared=encode_records(block,tokenizer,settings.get('max_length',256),settings.get('window_size',180),settings.get('overlap',112))
            predictions.extend(merge_predictions(model,prepared,block,4,device,threshold))
        report={'format':'cmeee-final-report-v1','evaluated_at':datetime.now(timezone.utc).isoformat(),
                'freeze_sha256':digest(manifest_path),'scope':manifest['independence_status'],
                'metrics':score([validate_record(r) for r in records],predictions),'records':len(records)}
        verify(manifest)
        create_json(output,report)
        manifest['evaluated_at']=report['evaluated_at'];manifest['report']=stamp(output)
        from app.knowledge import atomic_bytes
        atomic_bytes(manifest_path,json.dumps(manifest,ensure_ascii=False,indent=2).encode())
        return report

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze');f.add_argument('--data',required=True);f.add_argument('--used',nargs='+',required=True)
    f.add_argument('--model-dir',required=True);f.add_argument('--manifest',default='outputs/final_freeze.json')
    f.add_argument('--source',required=True);f.add_argument('--annotation-note',required=True);f.add_argument('--thresholds')
    e=sub.add_parser('evaluate');e.add_argument('--manifest',default='outputs/final_freeze.json');e.add_argument('--output',default='reports/final_metrics.json')
    a=parser.parse_args()
    if a.command=='freeze':result=freeze(a.data,a.used,a.model_dir,a.manifest,a.source,a.annotation_note,a.thresholds)
    else:result=evaluate(a.manifest,a.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
