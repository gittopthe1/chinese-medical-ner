"""Deterministic wording; each rewritten claim is checked against an exact quote."""
import re

PATTERNS={'F1':r'F\s*1','Recall':r'Recall|召回率?|查全率','Precision':r'Precision|精确率|查准率','Accuracy':r'Accuracy|准确率'}

def compose(question,quote):
    requested=[k for k,v in PATTERNS.items() if re.search(v,question,re.I)]
    if len(requested)==1 and not re.search(r'上限|提升|提高|差值|区别|公式|定义|分母|解释',question):
        metric=requested[0]
        values=set(re.findall(r'(?:'+PATTERNS[metric]+r')\s*(?:为|是|[:：])\s*([01](?:\.\d+)?%?)(?![\d.])',quote,re.I))
        if len(values)==1:
            value=values.pop()
            subject=('神经模型' if re.search(r'MacBERT|神经|跨度',quote,re.I) else
                     '候选分类模型' if '候选' in quote else '词典匹配基线' if '词典' in quote else '资料记录')
            scope='在验证集上' if re.search(r'验证集|验证记录|开发集',quote) else ''
            return {'answer':f'{subject}{scope}的 {metric} 是 **{value}**。[1]',
                    'style':'metric_template','claim':{'metric':metric,'value':value}}
    return {'answer':quote+' [1]','style':'source_excerpt','claim':None}

def grounded_answer(result,contents):
    sources=result.get('sources') or []
    if not sources:return False
    top=sources[0];a=top.get('evidence_char_start');b=top.get('evidence_char_end')
    doc=contents.get(top.get('document_id'),'');quote=top.get('excerpt','')
    if not(type(a) is int and type(b) is int and 0<=a<=b<len(doc) and doc[a:b+1]==quote):return False
    if result.get('answer_style') in ('metric_template','source_excerpt'):
        expected=compose(result.get('retrieval_question') or result['question'],quote)
        return result['answer']==expected['answer'] and result.get('answer_claim')==expected['claim']
    return quote in result.get('answer','')
