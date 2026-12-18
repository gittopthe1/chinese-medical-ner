"""Match operation and failure context, without supplying an answer or document ID."""
import re
from dataclasses import dataclass

SUBJECTS = {
    'chat': r'问答|回答|会话|对话|聊天|历史(?:页|记录)?|重试保存',
    'knowledge': r'知识库|资料|文档',
    'batch': r'批量|批次|本批|整批|逐条',
    'review': r'复核|修订|提案|原始预测|参考标签',
    'model': r'模型|权重|检查点|checkpoint',
}
ACTIONS = {
    'export': r'导出|另存|保存成|下载',
    'save': r'保存|写入|写进|存档|落盘|存不上|存不住|存不下|存不进|存不进去|没存(?:上|进|入)|写不(?:进|入)|写不上|数据库.{0,8}(?:只读|不可写|写入失败)',
    'import': r'导入|上传|添加资料|补充文档',
    'index': r'(?:重建|建立|更新|重做|重新建立).{0,4}索引|索引.{0,4}(?:更新|失败)',
    'cancel': r'取消|中断|停止|终止',
    'restore': r'恢复|找回|撤销|撤回',
    'remove': r'移除|删除|清除',
    'edit': r'编辑|修订|修改|改写|标注',
}
FAILURE = r'失败|无法|写不|存不|不成功|没成功|未成功|异常|出错|报错|故障|只读|尚未保存|未保存|没保存|没存(?:上|进|入)|没写进|未能|(?:保存|导入|写入|上传|导出).{0,3}(?:不了|不成|不进|不上|不下)'

@dataclass(frozen=True)
class ActionIntent:
    subject: str | None
    action: str
    failed: bool
    ambiguous: bool = False
    edit_targets: tuple[str, ...] = ()
    asks_effect: bool = False

    def accepts(self, sentence, paragraph=''):
        # The quote itself must mention the operation and failure condition.
        if not re.search(ACTIONS[self.action],sentence,re.I):
            return False
        if self.failed and not re.search(FAILURE,sentence,re.I):
            return False
        if self.asks_effect and not re.search(r'保留|已完成|丢失|覆盖|不受影响|仍|依然|结果|输出',sentence):
            return False
        for target in self.edit_targets:
            predicate=r'(?:编辑|修改|改写|覆盖|改动)'
            direct=predicate+r'.{0,20}'+re.escape(target)
            reverse=re.escape(target)+r'\s*(?:可以|不能|不会|允许|不允许|不应|不可|可)?\s*'+predicate
            if not (re.search(direct,sentence) or re.search(reverse,sentence)):
                return False
        if self.subject:
            present={k for k,p in SUBJECTS.items() if re.search(p,sentence,re.I)}
            if self.subject not in present:
                # Context is useful only for a sentence with no explicit other target.
                if present or not re.search(SUBJECTS[self.subject],paragraph,re.I):
                    return False
        return True

    def query_terms(self):
        terms={'chat':'问答 历史 会话 数据库','knowledge':'知识库 文档 资料',
               'batch':'批量 批次','review':'复核 修订 提案','model':'模型 权重'}
        return ' '.join((terms.get(self.subject,''),self.action_to_words(), '失败 无法' if self.failed else ''))

    def action_to_words(self):
        return {'save':'保存 写入','export':'导出 文件','import':'导入 上传',
                'index':'建立索引','cancel':'取消 中断','restore':'恢复',
                'remove':'移除 删除','edit':'编辑 修订'}[self.action]

    def clarification(self):
        if self.ambiguous:
            return '请说明具体是哪项操作，例如问答历史保存、资料导入或复核提案保存。'
        return None


def operation_intent(question):
    if re.search(r'重启|刷新', question) and re.search(r'问题|记录|历史|会话|问答', question):
        return None
    found=[(m.start(),order,name) for order,(name,pattern) in enumerate(ACTIONS.items())
           if (m:=re.search(pattern,question,re.I))]
    if not found:return None
    action=min(found)[2]
    # A failure after an earlier action still concerns the failed write operation.
    failure_text=re.sub(r'能不能|可不可以|能否|是否能','',question)
    failed=bool(re.search(FAILURE,failure_text,re.I) or re.search(r'不能(?:保存|写入|导入|导出)',failure_text))
    if failed and any(name=='save' for _,_,name in found):action='save'
    subjects={k for k,pattern in SUBJECTS.items() if re.search(pattern,question,re.I)}
    if not subjects and re.search(r'数据库|SQLite',question,re.I):subjects={'chat'}
    subject=next(iter(subjects)) if len(subjects)==1 else None
    ambiguous=(len(subjects)>1 or (not subjects and action=='save'))
    edit_targets=tuple(t for t in ('原始预测','参考标签') if t in question) if re.search(r'编辑|修改|改写|覆盖|改动',question) else ()
    asks_effect=bool(re.search(r'(?:后.{0,12}(?:怎样|什么|还|会|能)|结果|输出|保留|影响)',question))
    return ActionIntent(subject,action,failed and action in ('save','import','index','export'),ambiguous,edit_targets,asks_effect)
