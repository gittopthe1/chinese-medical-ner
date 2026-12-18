"""Backup UI: inspect first, explicit replacement acknowledgement, automatic safety copy."""
from __future__ import annotations

import gradio as gr

from .backup_service import BackupManager


def create_ui():
    try:
        result = BackupManager().create()
        return result["path"], "备份完成。请下载保存；仅包含已保存的数据。", gr.update(choices=BackupManager().list_saved(), value=None)
    except Exception as exc:
        return None, f"备份失败：{exc}", gr.update()


def inspect_ui(path):
    try:
        result = BackupManager().inspect(path)
        names = {
            "conversations": "会话",
            "turns": "问答轮次",
            "review_tasks": "复核项",
            "reviewed": "已复核项",
            "documents": "上传资料",
            "disabled_builtin": "已移除内置资料",
            "batch_jobs": "批量任务",
        }
        return (
            [[names[k], v] for k, v in result["summary"].items()],
            result["sha256"],
            "校验通过。确认范围后可恢复；恢复前会自动备份当前数据。",
            False,
        )
    except Exception as exc:
        return [], "", f"校验失败，当前数据未改变：{exc}", False


def restore_ui(path, fingerprint, confirmed, pending=None, review_draft=None, review_note=""):
    try:
        if pending:
            raise ValueError("当前页面有未保存问答，请先完成“重试保存”，再恢复")
        from .review_editor import dirty

        if dirty(review_draft, review_note):
            raise ValueError("当前页面有未保存复核修改，请先保存草稿或放弃并重载，再恢复")
        if not fingerprint:
            raise ValueError("请先点击“校验并预览”")
        result = BackupManager().restore(path, fingerprint, confirmed)
        note = "恢复完成。当前数据已替换；恢复前的自动备份可在下方下载。"
        if result["automatic_backup_is_raw"]:
            note += " 恢复前部分数据已损坏，已保存原文件副本供人工修复；该副本不能通过此页面直接恢复。"
        return (
            note,
            result["automatic_backup"],
            True,
            False,
            gr.update(choices=BackupManager().list_saved(), value=None),
        )
    except Exception as exc:
        try:
            options = gr.update(choices=BackupManager().list_saved(), value=None)
        except Exception:
            options = gr.update()
        return f"恢复未完成：{exc}", None, False, False, options


def mount_backup_page(demo, pending, review_guard=None):
    with gr.Tab("备份与恢复"):
        gr.Markdown(
            "### 保存一份完整的用户数据\n包含已保存问答、上传资料及其设置、复核记录、批量输入和进度。模型权重及页面中尚未保存的回答、复核修改不包含在备份中。"
        )
        create = gr.Button("一键生成备份", variant="primary")
        download = gr.File(label="下载新备份", interactive=False)
        notice = gr.Markdown()
        gr.Markdown("### 从备份恢复\n恢复会覆盖当前已保存的上述数据。请先停止正在运行的批量任务；系统会校验备份，并自动保留恢复前的备份。")
        upload = gr.File(label="选择备份 ZIP（最多 100 MB）", file_types=[".zip"], type="filepath")
        preview = gr.Button("校验并预览")
        summary = gr.Dataframe(headers=["数据类型", "数量"], interactive=False, label="备份内的数据数量")
        fingerprint = gr.State("")
        confirm = gr.Checkbox(label="我已核对备份内容，确认用它覆盖当前已保存的数据", value=False)
        restore = gr.Button("恢复已校验的备份")
        before = gr.File(label="下载恢复前的自动备份", interactive=False)
        success = gr.State(False)
        gr.Markdown("### 已生成的备份")
        saved = gr.Dropdown(choices=[], label="最近 100 份本机备份")
        refresh = gr.Button("刷新备份列表")
        saved_file = gr.File(label="下载所选备份", interactive=False)
        create.click(create_ui, outputs=[download, notice, saved], concurrency_id="data-maintenance", concurrency_limit=1)
        preview.click(inspect_ui, upload, [summary, fingerprint, notice, confirm], concurrency_id="data-maintenance", concurrency_limit=1)
        upload.change(lambda: ("", False, []), outputs=[fingerprint, confirm, summary])
        event = restore.click(
            restore_ui,
            [upload, fingerprint, confirm, pending] + list(review_guard or []),
            [notice, before, success, confirm, saved],
            concurrency_id="data-maintenance",
            concurrency_limit=1,
        )
        refresh.click(lambda: gr.update(choices=BackupManager().list_saved(), value=None), outputs=saved)
        saved.change(lambda name: BackupManager().saved_path(name) if name else None, saved, saved_file)
        demo.load(lambda: gr.update(choices=BackupManager().list_saved(), value=None), outputs=saved)
        return event, success
