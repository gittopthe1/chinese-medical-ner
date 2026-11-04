"""Review proposals never overwrite model predictions or reference labels."""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
from src.user_state import guarded, data_lock
from .batch_service import validate_entities
from .knowledge import atomic_bytes


def errors(prediction,reference):
    if reference is None:return [{'code':'待标注','type':e['type']} for e in prediction] or [{'code':'待标注','type':''}]
    ps={(e['type'],e['start'],e['end']) for e in prediction};rs={(e['type'],e['start'],e['end']) for e in reference};out=[]
    for kind,a,b in sorted(rs-ps):
        code=('分类不一致' if any((x,y)==(a,b) for _,x,y in ps) else
              '边界不一致' if any(k==kind and a<=y and x<=b for k,x,y in ps) else '漏检')
        out.append({'code':code,'type':kind,'start':a,'end':b})
    for kind,a,b in sorted(ps-rs):out.append({'code':'多检','type':kind,'start':a,'end':b})
    return out or [{'code':'匹配','type':''}]

class ReviewStore:
    @guarded
    def __init__(self,path=None):
        self.path=Path(path or os.environ.get('REVIEW_DB','outputs/review.sqlite3'))
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connection() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS review_tasks (
                id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE NOT NULL, text TEXT NOT NULL,
                prediction TEXT NOT NULL, reference TEXT, proposal TEXT NOT NULL, source TEXT NOT NULL,
                error_info TEXT NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL, updated_at TEXT NOT NULL)''')
    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path,timeout=15);db.row_factory=sqlite3.Row
        try:
            with db:yield db
        finally:db.close()
    @guarded
    def add(self,text,prediction,reference=None,source=None):
        if not isinstance(text,str) or not 1<=len(text)<=10000 or not text.strip():raise ValueError('文本须为 1–10000 字')
        pred=validate_entities(text,prediction);ref=None if reference is None else validate_entities(text,reference)
        encode=lambda value:json.dumps(value,ensure_ascii=False,sort_keys=True)
        fingerprint=sha256(encode([text,pred,ref]).encode()).hexdigest()
        task_id=uuid4().hex
        with self.connection() as db:
            db.execute('INSERT OR IGNORE INTO review_tasks VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                (task_id,fingerprint,text,encode(pred),None if ref is None else encode(ref),encode(pred),encode(source or {}),encode(errors(pred,ref)),'pending','',datetime.now(timezone.utc).isoformat()))
            return db.execute('SELECT id FROM review_tasks WHERE fingerprint=?',(fingerprint,)).fetchone()['id']
    @guarded
    def get(self,task_id):
        with self.connection() as db:row=db.execute('SELECT * FROM review_tasks WHERE id=?',(task_id,)).fetchone()
        if row is None:return None
        row=dict(row)
        for key in ('prediction','reference','proposal','source','error_info'):
            row[key]=json.loads(row[key]) if row[key] is not None else None
        row['revision']=sha256(json.dumps(row,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        return row
    @guarded
    def list(self,status='all',error_code='all',kind='all',limit=100):
        if status not in ('all','pending','reviewed'):raise ValueError('状态无效')
        if not 1<=int(limit)<=100000:raise ValueError('数量无效')
        with self.connection() as db:
            rows=db.execute('SELECT id FROM review_tasks '+('WHERE status=? ' if status!='all' else '')+'ORDER BY updated_at DESC',() if status=='all' else (status,)).fetchall()
        out=[]
        for row in rows:
            item=self.get(row['id'])
            if error_code!='all' and not any(e['code']==error_code for e in item['error_info']):continue
            if kind!='all' and not any(e['type']==kind for e in item['error_info']):continue
            out.append(item)
            if len(out)>=limit:break
        return out
    @guarded
    def save(self,task_id,proposal,note='',expected_revision=None,mark_reviewed=True):
        row=self.get(task_id)
        if row is None:raise ValueError('复核项不存在')
        if expected_revision is not None and expected_revision!=row['revision']:
            raise ValueError('此项已在其他页面更新；当前草稿保留，请放弃并重载后再核对')
        if type(mark_reviewed) is not bool:raise ValueError('复核状态无效')
        if isinstance(proposal,str):proposal=json.loads(proposal)
        if isinstance(proposal,dict):proposal=proposal.get('entities')
        proposal=validate_entities(row['text'],proposal)
        if len(str(note))>2000:raise ValueError('备注最多 2000 字')
        with self.connection() as db:
            db.execute('UPDATE review_tasks SET proposal=?,note=?,status=?,updated_at=? WHERE id=?',
                (json.dumps(proposal,ensure_ascii=False),str(note),'reviewed' if mark_reviewed else 'pending',datetime.now(timezone.utc).isoformat(),task_id))
        return self.get(task_id)
    @guarded
    def summary(self):
        with self.connection() as db:
            rows=db.execute('SELECT status,error_info FROM review_tasks').fetchall()
        codes={};kinds={};reviewed=0
        for row in rows:
            reviewed+=row['status']=='reviewed'
            items=json.loads(row['error_info'])
            for code in {e['code'] for e in items}:codes[code]=codes.get(code,0)+1
            for kind in {e['type'] for e in items if e['type']}:kinds[kind]=kinds.get(kind,0)+1
        total=len(rows)
        return {'total':total,'pending':total-reviewed,'reviewed':reviewed,
                'fraction':reviewed/total if total else 0.,'error_codes':codes,'kinds':kinds}
    @guarded
    def export(self,path,reviewed_only=True):
        rows=self.list(status='reviewed' if reviewed_only else 'all',limit=100000)
        data={'format':'cmeee-reviewed-proposals-v1','eligible_for_independent_test':False,
              'scope':'人工修订提案；保留原预测及参考标签，不属于独立测试集','records':rows}
        atomic_bytes(path,json.dumps(data,ensure_ascii=False,indent=2).encode());return str(path)

def read_review_file(path):
    path=Path(path)
    if path.suffix.lower()!='.json' or path.stat().st_size>20_000_000:raise ValueError('仅支持不超过 20 MB 的 JSON')
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    if data.get('format') not in ('cmeee-review-v1','cmeee-batch-v1'):raise ValueError('文件格式须为 cmeee-review-v1 或 cmeee-batch-v1')
    rows=data.get('records')
    if not isinstance(rows,list) or not 1<=len(rows)<=500:raise ValueError('复核文件须含 1–500 条记录')
    out=[]
    for i,row in enumerate(rows,1):
        if data['format']=='cmeee-batch-v1' and row.get('status')=='error':continue
        text=row.get('text')
        if not isinstance(text,str) or not text.strip() or len(text)>10000:raise ValueError(f'第 {i} 行文本无效')
        pred=validate_entities(text,row.get('prediction',row.get('entities')))
        ref=row.get('reference');ref=None if ref is None else validate_entities(text,ref)
        out.append((text,pred,ref,row.get('source',{'file':path.name,'row':i,'id':row.get('id')})))
    return out

@guarded
def import_review_file(path,store=None):
    rows=read_review_file(path);store=store or ReviewStore()
    return [store.add(*row) for row in rows]
