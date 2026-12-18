"""The running page exposes the same bounded checks as the dependency-free CLI."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import gradio as gr

from src.diagnostics import STATES, collect, save_report


def run_check(probe: bool = False):
    try:
        report = collect(probe=bool(probe))
        count = report["counts"]
        summary = f"检查完成：{count['error']} 项需处理，{count['warning']} 项提醒。"
        summary += " 本次包含实际模型加载和自编样例。" if probe else " 本次为基础检查，实际模型加载需勾选上方选项。"
        rows = [[c["title"], STATES[c["status"]], c["detail"], c["action"]] for c in report["checks"]]
        return summary, rows, report, None
    except Exception as exc:
        return f"检查未完成：{type(exc).__name__}: {exc}", [], None, None


def export_check(report):
    if not isinstance(report, dict) or report.get("format") != "cmeee-environment-v1":
        raise gr.Error("请先运行一次环境检查")
    try:
        return save_report(report, Path("outputs/diagnostics") / (uuid4().hex + ".json"))
    except OSError as exc:
        raise gr.Error(f"报告未能保存：{exc}。请核对 outputs/diagnostics 的写入权限。") from exc


def mount_diagnostics() -> None:
    with gr.Accordion("环境检查与故障处理", open=False):
        gr.Markdown(
            "检查当前 Python、依赖、模型文件、知识索引和数据位置，按检查项显示处理建议。修改依赖、模型或环境变量后请重启项目。报告包含本机路径和版本，不含问答或资料原文。"
        )
        probe = gr.Checkbox(label="验证模型加载并运行自编样例（较慢，每个检查进程最多 45 秒）", value=False)
        with gr.Row():
            run = gr.Button("运行环境检查", variant="primary", elem_id="diagnostic-run")
            export = gr.Button("下载本次诊断报告", elem_id="diagnostic-export")
        summary = gr.Markdown(elem_id="diagnostic-summary")
        table = gr.Dataframe(
            headers=["检查项", "状态", "说明", "处理建议"],
            datatype=["str"] * 4,
            interactive=False,
            wrap=True,
            elem_id="diagnostic-table",
        )
        report = gr.State(None)
        download = gr.File(label="诊断报告 JSON", interactive=False, elem_id="diagnostic-download")
        run.click(
            run_check,
            probe,
            [summary, table, report, download],
            api_name="check_environment",
            concurrency_id="diagnostics",
            concurrency_limit=1,
        )
        export.click(
            export_check,
            report,
            download,
            api_name="export_diagnostics",
            concurrency_id="diagnostics",
            concurrency_limit=1,
        )
