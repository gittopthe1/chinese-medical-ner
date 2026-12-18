"""Document, batch, active learning export and human review pages for the local demo."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import gradio as gr

from src.active_learning import export_reviewed_to_cmeee

from .batch_service import LABELS, export_job, iter_batch, list_jobs, resume_job, retry_failed
from .knowledge import KnowledgeManager
from .review_service import ReviewStore, import_review_file


def kb_refresh():
    try:
        rows = KnowledgeManager().catalog()
        table = [
            [r["title"], "启用" if r["enabled"] else "已移除", r.get("version", ""), "内置资料" if r["origin"] == "builtin" else "上传资料"]
            for r in rows
        ]
        return table, gr.update(
            choices=[(r["title"] + ("（已移除）" if not r["enabled"] else ""), r["id"]) for r in rows],
            value=None,
        )
    except Exception as exc:
        raise gr.Error(f"读取资料失败：{exc}") from exc


def kb_preview(path):
    try:
        item = KnowledgeManager().preview(path)
        return item["text"][:6000], Path(path).stem, f"预览：{item['characters']} 字。确认标题后点击“导入并更新索引”。"
    except Exception as exc:
        return "", gr.update(), f"预览失败：{exc}"


def kb_import(path, title, url, version):
    try:
        result = KnowledgeManager().import_document(path, title, url, version)
        return ("资料已存在，无需重复导入。" if result["duplicate"] else "已导入，可以在问答页提问。"), *kb_refresh()
    except Exception as exc:
        return f"导入失败，本次更改未生效：{exc}", *kb_refresh()


def kb_remove(doc_id):
    try:
        KnowledgeManager().remove(doc_id)
        return "已从当前知识库移除；内置资料可恢复。", *kb_refresh()
    except Exception as exc:
        return f"移除失败：{exc}", *kb_refresh()


def kb_restore(doc_id):
    try:
        KnowledgeManager().restore_builtin(doc_id)
        return "已恢复内置资料。", *kb_refresh()
    except Exception as exc:
        return f"恢复失败：{exc}", *kb_refresh()


def kb_rebuild():
    try:
        result = KnowledgeManager().rebuild()
        return f"索引已更新：{len(result['documents'])} 份资料。"
    except Exception as exc:
        return f"更新失败，原索引保留：{exc}"


def kb_view(doc_id):
    if not doc_id:
        return ""
    try:
        text = KnowledgeManager().text(doc_id)
        return text[:6000] + ("\n\n（预览前 6000 字）" if len(text) > 6000 else "")
    except Exception as exc:
        return f"无法预览：{exc}"


def batch_table(rows):
    output = []
    for row in rows:
        for e in row["entities"] or [{}]:
            output.append(
                [
                    row["row_index"],
                    row["id"],
                    row["text"][:80],
                    e.get("text", ""),
                    LABELS.get(e.get("type", ""), ""),
                    e.get("start", ""),
                    e.get("end", ""),
                    row["status"],
                ]
            )
    return output[:100]


JOB_LABELS = {
    "queued": "等待处理",
    "running": "运行中",
    "cancelled": "已取消",
    "interrupted": "待续跑",
    "completed": "已完成",
    "completed_with_errors": "完成（有失败项）",
    "damaged": "文件异常",
}


def job_refresh(latest_path=None):
    rows = list_jobs()
    preferred = Path(latest_path).parent.name if latest_path else None
    if preferred not in {r["job_id"] for r in rows}:
        preferred = None
    return (
        [
            [
                r["job_id"][:8],
                JOB_LABELS.get(r["state"], r["state"]),
                f"{r['processed']}/{r['total']}",
                r["errors"],
                datetime.fromisoformat(r["updated_at"]).astimezone(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M")
                if r.get("updated_at")
                else "",
            ]
            for r in rows
        ],
        gr.update(
            choices=[(f"{r['job_id'][:8]} · {JOB_LABELS.get(r['state'], r['state'])} · {r['processed']}/{r['total']}", r["job_id"]) for r in rows],
            value=preferred,
        ),
    )


def job_view(job_id):
    if not job_id:
        return [], "请选择一个任务。", None, ""
    try:
        result = export_job(job_id)
        meta = result["metadata"]
        return (
            batch_table(result["records"]),
            f"任务 {job_id[:8]}：已处理 {meta['processed']}/{meta['total']}。可下载完整结果；未完成任务可续跑，失败项可另建任务重跑。",
            result["files"],
            result["path"],
        )
    except Exception as exc:
        return [], f"读取失败：{exc}", None, ""


def batch_ui(path, job_id=None, action="new", progress=gr.Progress()):
    try:
        if action == "new":
            if not path:
                raise ValueError("请先上传 TXT 或 CSV")
            iterator = iter_batch(path)
        elif action == "resume":
            iterator = resume_job(job_id)
        elif action == "retry":
            iterator = retry_failed(job_id)
        else:
            raise ValueError("任务操作无效")
        try:
            for result in iterator:
                meta = result["metadata"]
                progress((meta["processed"], meta["total"]), desc="逐条识别")
                failed = sum(r["status"] == "error" for r in result["records"])
                yield (
                    batch_table(result["records"]),
                    f"任务 {meta['job_id'][:8]}：已处理 {meta['processed']}/{meta['total']} 条，失败 {failed} 条。表格最多预览 100 行。",
                    result["files"],
                    result["path"],
                )
        finally:
            iterator.close()
    except Exception as exc:
        raise gr.Error(f"批量操作失败：{exc}") from exc


def resume_ui(job_id):
    yield from batch_ui(None, job_id, "resume")


def retry_ui(job_id):
    yield from batch_ui(None, job_id, "retry")


def review_refresh(status="all", code="all", kind="all"):
    try:
        rows = ReviewStore().list(status, code, kind)
        return (
            gr.update(
                choices=[(f"{'已复核' if r['status'] == 'reviewed' else '待复核'} · {r['text'][:35]}", r["id"]) for r in rows],
                value=rows[0]["id"] if rows else None,
            ),
            f"当前筛选显示 {len(rows)} 项（最多 100 项）。",
        )
    except Exception as exc:
        return gr.update(choices=[], value=None), f"读取失败：{exc}"


def review_import(path, status="all", code="all", kind="all"):
    try:
        if not path:
            raise ValueError("请先选择文件，或先完成一批识别")
        ids = import_review_file(path)
        picker, note = review_refresh(status, code, kind)
        return picker, f"已处理 {len(ids)} 条导入记录；重复项自动合并。" + note
    except Exception as exc:
        return gr.update(), f"导入失败：{exc}"


def review_view(task_id, highlight):
    row = ReviewStore().get(task_id) if task_id else None
    if not row:
        return "", "", {}, "[]", ""
    return (
        row["text"],
        highlight({"text": row["text"], "entities": row["prediction"]}),
        {"原始预测": row["prediction"], "参考标签": row["reference"], "差异": row["error_info"], "来源": row["source"]},
        json.dumps(row["proposal"], ensure_ascii=False, indent=2),
        row["note"],
    )


def review_save(task_id, proposal, note, status, code, kind):
    try:
        ReviewStore().save(task_id, proposal, note)
        picker, info = review_refresh(status, code, kind)
        return picker, "已保存修订提案，原始预测与参考标签保留。" + info
    except Exception as exc:
        return gr.update(), f"保存失败：{exc}"


def review_export():
    try:
        path = Path("outputs/review_exports") / (uuid4().hex + ".json")
        return ReviewStore().export(path), "已导出已复核提案；这些记录不能作为独立测试集。"
    except Exception as exc:
        return None, f"导出失败：{exc}"


def review_export_active_learning():
    try:
        path = Path("outputs/review_exports") / (f"active_train_{uuid4().hex[:8]}.json")
        summary = export_reviewed_to_cmeee(output_path=path, forbidden_paths=["data/CMeEE_dev.json"])
        return (
            summary["output"],
            f"已导出 {summary['exported_records']} 条已复核样本用于增量微调（已过滤与验证集重叠 {summary['skipped_forbidden_overlap']} 条）。",
        )
    except Exception as exc:
        return None, f"导出训练集失败：{exc}"


def mount_pages(demo, highlight, status_text, status_panel, chat_reset=None):
    with gr.Tab("知识库管理"):
        gr.Markdown(
            "### 导入资料，预览后即可提问\n支持 TXT / Markdown（最多 2 MB）与 PDF / DOCX（最多 20 MB）。内置资料移除后可以恢复。"
        )
        with gr.Row():
            upload = gr.File(label="选择资料", file_types=[".txt", ".md", ".pdf", ".docx"], type="filepath")
            with gr.Column():
                title = gr.Textbox(label="标题", max_length=120)
                url = gr.Textbox(label="来源链接（可选）")
                version = gr.Textbox(label="资料版本（可选）")
        preview = gr.Button("预览资料")
        preview_text = gr.Textbox(label="内容预览（最多 6000 字）", lines=8, interactive=False)
        with gr.Row():
            commit = gr.Button("导入并更新索引", variant="primary")
            rebuild = gr.Button("重新建立索引")
        notice = gr.Markdown()
        catalog = gr.Dataframe(headers=["标题", "状态", "版本", "来源"], datatype=["str"] * 4, interactive=False)
        selected = gr.Dropdown(label="选择已登记资料", choices=[])
        with gr.Row():
            refresh = gr.Button("刷新资料列表")
            remove = gr.Button("移除所选资料")
            restore = gr.Button("恢复所选内置资料")
        view = gr.Textbox(label="所选资料预览", lines=6, interactive=False)
        preview.click(kb_preview, upload, [preview_text, title, notice])
        commit.click(
            kb_import,
            [upload, title, url, version],
            [notice, catalog, selected],
            concurrency_id="knowledge",
            concurrency_limit=1,
        ).then(status_text, outputs=status_panel)
        rebuild.click(kb_rebuild, outputs=notice, concurrency_id="knowledge", concurrency_limit=1).then(
            status_text, outputs=status_panel
        )
        refresh.click(kb_refresh, outputs=[catalog, selected])
        remove.click(
            kb_remove,
            selected,
            [notice, catalog, selected],
            concurrency_id="knowledge",
            concurrency_limit=1,
        ).then(status_text, outputs=status_panel)
        restore.click(
            kb_restore,
            selected,
            [notice, catalog, selected],
            concurrency_id="knowledge",
            concurrency_limit=1,
        ).then(status_text, outputs=status_panel)
        selected.change(kb_view, selected, view)
        demo.load(kb_refresh, outputs=[catalog, selected])

    with gr.Tab("批量实体识别"):
        gr.Markdown(
            "### 一次处理多条文本\nTXT 每个非空行一条；CSV 必须有 text 列，可选 id 列。每批最多 200 条，每条最多 10000 字，文件最多 2 MB。"
        )
        batch_file = gr.File(label="上传 TXT / CSV", file_types=[".txt", ".csv"], type="filepath")
        gr.File(value="examples/batch_input.csv", label="下载 CSV 示例（人工编写）", interactive=False)
        with gr.Row():
            start = gr.Button("开始批量识别", variant="primary")
            stop = gr.Button("取消当前批次")
        batch_notice = gr.Markdown()
        table = gr.Dataframe(
            headers=["行号", "ID", "原文预览", "实体", "类别", "起点", "终点", "状态"],
            interactive=False,
        )
        downloads = gr.File(label="下载完整 JSON / CSV", file_count="multiple", interactive=False)
        latest = gr.State("")
        to_review = gr.Button("把本批结果加入错误复核")
        gr.Markdown(
            "### 历史任务与续跑\n输入和进度保存在本机，重启后可刷新任务列表继续。续跑要求模型与阈值配置一致；重跑失败项会新建任务并保留原结果。"
        )
        jobs = gr.Dataframe(headers=["任务编号", "状态", "进度", "失败条数", "更新时间（北京时间）"], interactive=False)
        chosen = gr.Dropdown(label="选择历史任务", choices=[])
        with gr.Row():
            refresh_jobs = gr.Button("刷新任务列表")
            continue_job = gr.Button("继续未完成任务")
            retry_job = gr.Button("新建任务重跑失败项")
        event = start.click(
            batch_ui, batch_file, [table, batch_notice, downloads, latest], concurrency_id="batch", concurrency_limit=1
        )
        resume_event = continue_job.click(
            resume_ui, chosen, [table, batch_notice, downloads, latest], concurrency_id="batch", concurrency_limit=1
        )
        retry_event = retry_job.click(
            retry_ui, chosen, [table, batch_notice, downloads, latest], concurrency_id="batch", concurrency_limit=1
        )
        stop.click(
            lambda: "已请求取消。当前一条处理结束后停止，已完成部分可在历史任务中下载或续跑。",
            outputs=batch_notice,
            cancels=[event, resume_event, retry_event],
            queue=False,
        )
        refresh_jobs.click(job_refresh, outputs=[jobs, chosen])
        chosen.change(job_view, chosen, [table, batch_notice, downloads, latest])
        demo.load(job_refresh, outputs=[jobs, chosen])
        for completed in (event, resume_event, retry_event):
            completed.then(job_refresh, inputs=latest, outputs=[jobs, chosen])

    with gr.Tab("错误复核"):
        gr.Markdown("### 可视化实体复核\n原始预测和参考标签保留，修订用于人工分析与闭环微调，不作为独立测试分数。")
        with gr.Accordion("导入复核项与格式示例", open=False):
            review_file = gr.File(
                label="导入批量结果或复核 JSON", file_types=[".json"], type="filepath", elem_id="review-import-file"
            )
            gr.File(value="examples/review_demo.json", label="下载复核格式示例（人工编写）", interactive=False)
            import_button = gr.Button("导入复核项", elem_id="review-import")
        with gr.Row():
            status = gr.Dropdown(
                [("全部", "all"), ("待复核", "pending"), ("已复核", "reviewed")], value="all", label="复核状态"
            )
            code = gr.Dropdown(
                [("全部", "all")] + [(x, x) for x in ("漏检", "多检", "分类不一致", "边界不一致", "待标注", "匹配")],
                value="all",
                label="差异类型",
            )
            kind = gr.Dropdown([("全部", "all")] + [(v, k) for k, v in LABELS.items()], value="all", label="实体类别")
        refresh_review = gr.Button("刷新筛选", elem_id="review-refresh")
        review_notice = gr.Markdown()
        picker = gr.Dropdown(label="选择复核项", choices=[], interactive=True, elem_id="review-task-picker")
        from .review_pages import mount_editor, stats_view

        workbench = mount_editor(demo, picker, code, kind, status, highlight)
        refresh_review.click(review_refresh, [status, code, kind], [picker, review_notice]).then(
            stats_view, outputs=workbench["stats"]
        )
        import_button.click(review_import, [review_file, status, code, kind], [picker, review_notice]).then(
            stats_view, outputs=workbench["stats"]
        )
        to_review.click(review_import, [latest, status, code, kind], [picker, review_notice]).then(
            stats_view, outputs=workbench["stats"]
        )
        with gr.Accordion("导出已复核提案与主动学习训练集", open=False):
            with gr.Row():
                export = gr.Button("导出已复核提案")
                export_train = gr.Button("导出闭环微调训练集")
            review_download = gr.File(label="下载导出文件", interactive=False)
        export.click(review_export, outputs=[review_download, review_notice])
        export_train.click(review_export_active_learning, outputs=[review_download, review_notice])

    from .backup_pages import mount_backup_page

    pending = chat_reset[-1] if chat_reset else gr.State([])
    restored, ok = mount_backup_page(demo, pending, (workbench["state"], workbench["note"]))
    restored.then(workbench["reset"], ok, workbench["outputs"]).then(stats_view, outputs=workbench["stats"])
    if chat_reset:

        def reset_chat(success):
            return ("", [], "", "数据已恢复，请开始新会话。", []) if success else tuple(gr.update() for _ in chat_reset)

        restored.then(reset_chat, ok, list(chat_reset))
    restored.then(kb_refresh, outputs=[catalog, selected]).then(job_refresh, outputs=[jobs, chosen]).then(
        review_refresh, [status, code, kind], [picker, review_notice]
    )
    restored.then(
        lambda success: ([], None, "") if success else (gr.update(), gr.update(), gr.update()),
        ok,
        [table, downloads, latest],
    )
    restored.then(status_text, outputs=status_panel)
