"""Pure draft editing, original-text offsets, bounded undo and optimistic saves."""
import json
import math
from copy import deepcopy

from .batch_service import validate_entities

UNDO_LIMIT=20

def display_mapping(text):
    """Textarea normalizes newlines; retain a map to original codepoint boundaries."""
    chars=[];boundaries=[0];i=0
    while i<len(text):
        c=text[i];i+=1
        if c=='\r':
            if i<len(text) and text[i]=='\n':i+=1
            c='\n'
        chars.append(c);boundaries.append(i)
    return ''.join(chars),boundaries

def browser_span(text,index,selected):
    if not isinstance(index,(tuple,list)) or len(index)!=2 or any(type(x) is not int for x in index):
        raise ValueError('请选择一段原文')
    shown,mapping=display_mapping(text)
    utf16={0:0};n=0
    for i,c in enumerate(shown):
        n+=2 if ord(c)>0xffff else 1;utf16[n]=i+1
    a,b=index
    if a not in utf16 or b not in utf16 or a>=b:raise ValueError('选区为空或截断了字符')
    first,last=utf16[a],utf16[b]
    if not isinstance(selected,str) or shown[first:last]!=display_mapping(selected)[0]:
        raise ValueError('选区与当前原文不一致，请重新选取')
    if not shown[first:last].strip():raise ValueError('实体不能只含空白')
    return mapping[first],mapping[last]-1

def position(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or int(value)!=value:
        raise ValueError('位置必须是整数')
    return int(value)

def field_span(text,start,end,kind):
    a,b=position(start),position(end)
    entity={'text':text[a:b+1],'type':kind,'start':a,'end':b}
    if not entity['text'].strip():raise ValueError('实体不能为空或只含空白')
    return validate_entities(text,[entity])[0]

def from_row(row):
    if not row:raise ValueError('复核项不存在，请刷新列表')
    return deepcopy({'task_id':row['id'],'text':row['text'],'prediction':row['prediction'],
        'reference':row['reference'],'source':row['source'],'error_info':row['error_info'],
        'base_revision':row['revision'],'base_entities':row['proposal'],'base_note':row['note'],
        'status':row['status'],'entities':row['proposal'],'undo':[],'redo':[]})

def require(draft):
    if not isinstance(draft,dict) or not draft.get('task_id'):raise ValueError('请先载入一个复核项')
    return draft

def dirty(draft,note=''):
    return bool(draft and (draft['entities']!=draft['base_entities'] or (note or '')!=draft['base_note']))

def load(store,task_id,draft=None,note='',discard=False):
    if dirty(draft,note) and not discard:raise ValueError('有未保存复核修改，请先保存草稿或放弃并重载本项')
    if not task_id:raise ValueError('请选择复核项')
    return from_row(store.get(task_id))

def _replace(draft,entities):
    draft=require(draft);entities=validate_entities(draft['text'],entities)
    result=deepcopy(draft)
    if entities!=draft['entities']:
        result['undo']=(draft['undo']+[deepcopy(draft['entities'])])[-UNDO_LIMIT:]
        result['redo']=[];result['entities']=entities
    return result

def selected_entity(draft,index):
    draft=require(draft)
    try:i=int(index)
    except (TypeError,ValueError):raise ValueError('请先点击一行实体') from None
    if str(i)!=str(index) or not 0<=i<len(draft['entities']):raise ValueError('实体已变化，请重新选择')
    return i,draft['entities'][i]

def add(draft,start,end,kind):
    draft=require(draft)
    return _replace(draft,draft['entities']+[field_span(draft['text'],start,end,kind)])

def update(draft,index,start,end,kind):
    i,_=selected_entity(draft,index);entities=deepcopy(draft['entities'])
    entities[i]=field_span(draft['text'],start,end,kind)
    return _replace(draft,entities)

def delete(draft,index):
    i,_=selected_entity(draft,index)
    return _replace(draft,draft['entities'][:i]+draft['entities'][i+1:])

def seed(draft,source):
    require(draft)
    if source not in ('prediction','reference'):raise ValueError('提案来源无效')
    if draft[source] is None:raise ValueError('此项没有参考标签')
    return _replace(draft,deepcopy(draft[source]))

def import_json(draft,payload):
    data=json.loads(payload)
    if isinstance(data,dict):data=data.get('entities')
    return _replace(draft,data)

def undo(draft,redo=False):
    require(draft);result=deepcopy(draft);source='redo' if redo else 'undo';target='undo' if redo else 'redo'
    if not result[source]:raise ValueError('没有可重做的修改' if redo else '没有可撤销的修改')
    result[target]=(result[target]+[deepcopy(result['entities'])])[-UNDO_LIMIT:]
    result['entities']=result[source].pop()
    return result

def save(store,draft,note='',mark_reviewed=True):
    require(draft)
    row=store.save(draft['task_id'],draft['entities'],note,expected_revision=draft['base_revision'],mark_reviewed=mark_reviewed)
    return from_row(row)
