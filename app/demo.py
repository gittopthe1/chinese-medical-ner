"""Run from project root: python -m app.demo (local, single-user demo)."""
from __future__ import annotations

import html
import inspect
import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Any

import gradio as gr

from src.rag import load_index

from .chat_service import STORAGE_ERRORS, persist_pending, respond, respond_stream
from .common import infer_detailed, model_status
from .history import (
    delete_conversation,
    get_conversation,
    list_conversations,
    rename_conversation,
    set_favorite,
    set_feedback,
)
from .tool_pages import mount_pages

LABELS = {
    "dis": "疾病",
    "sym": "临床表现",
    "dru": "药物",
    "equ": "医疗设备",
    "pro": "医疗程序",
    "bod": "身体",
    "ite": "检验项目",
    "mic": "微生物",
    "dep": "科室",
}
COLORS = [
    "#dbeafe",
    "#fce7f3",
    "#dcfce7",
    "#ffedd5",
    "#ede9fe",
    "#ccfbf1",
    "#fef9c3",
    "#e0e7ff",
    "#fae8ff",
]
BORDER_COLORS = [
    "#2563eb",
    "#db2777",
    "#16a34a",
    "#ea580c",
    "#7c3aed",
    "#0d9488",
    "#ca8a04",
    "#4f46e5",
    "#c026d3",
]
CSS = """
.gradio-container {max-width: 1140px !important; margin: auto !important; font-family: 'Microsoft YaHei', sans-serif;}
body {background: linear-gradient(150deg, #eff6ff 0%, #f8fafc 50%, #edf7f5 100%);}
.hero {padding: 22px 28px; border-radius: 20px; background: linear-gradient(110deg, #102a43, #176a84); color: white; margin: 12px 0 18px;}
.hero h1 {font-size: 26px; margin: 0 0 7px; color: white;}
.hero p {margin: 0; color: #d9eef6; line-height: 1.6;}
.muted {color: #62748a; font-size: 13px;}
.entity-panel {background: #fff; border: 1px solid #dbe5ef; border-radius: 14px; padding: 16px; overflow-x: auto;}
.entity-panel table {width: 100%; border-collapse: collapse; margin-top: 16px; font-size: 14px;}
.entity-panel td, .entity-panel th {padding: 8px 10px; border-bottom: 1px solid #edf0f5; text-align: left;}
.entity-lanes {margin-top: 12px; padding-top: 10px; border-top: 1px dashed #dbe5ef;}
.lane-pill {display: inline-block; margin: 3px 6px 3px 0; padding: 3px 9px; border-radius: 999px; font-size: 12px; border-left: 3px solid;}
.source-card {background: #fff; border: 1px solid #dbe5ef; border-radius: 12px; padding: 13px 16px; margin: 8px 0;}
.source-card b {color: #164e63;} .source-card small {color: #64748b;}
"""


def _label_name(kind: str) -> str:
    return LABELS.get(kind, kind)


def _color_idx(kind: str) -> int:
    keys = list(LABELS)
    return keys.index(kind) if kind in LABELS else (abs(hash(kind)) % len(COLORS))


def _render_nested_lanes(entities: list[dict[str, Any]]) -> str:
    if not entities:
        return ""
    # Assign non-overlapping horizontal lanes for nested entity visualization
    lanes: list[list[dict[str, Any]]] = []
    for ent in sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"]))):
        placed = False
        for lane in lanes:
            if ent["start"] > lane[-1]["end"]:
                lane.append(ent)
                placed = True
                break
        if not placed:
            lanes.append([ent])

    lane_rows: list[str] = []
    for level, lane in enumerate(lanes, 1):
        pills = []
        for e in lane:
            idx = _color_idx(e["type"])
            canon = f" → {html.escape(e['canonical'])}" if e.get("canonical") and e["canonical"] != e["text"] else ""
            conf = f" · {e['confidence']:.0%}" if "confidence" in e else ""
            pills.append(
                f'<span class="lane-pill" style="background:{COLORS[idx]};border-left-color:{BORDER_COLORS[idx]}">'
                f"<b>{html.escape(_label_name(e['type']))}</b> {html.escape(e['text'])}{canon} "
                f"<small>[{e['start']}–{e['end']}{conf}]</small></span>"
            )
        lane_rows.append(f'<div style="margin:2px 0"><span class="muted">L{level}:</span> {"".join(pills)}</div>')
    return '<div class="entity-lanes">' + "".join(lane_rows) + "</div>"


def highlight(result: dict[str, Any], show_table: bool = True) -> str:
    text = result["text"]
    entities = result["entities"]
    boundaries = {0, len(text)}
    for e in entities:
        boundaries.update((e["start"], e["end"] + 1))
    chunks = []
    points = sorted(boundaries)
    for a, b in zip(points, points[1:], strict=False):
        active = sorted({e["type"] for e in entities if e["start"] <= a and b <= e["end"] + 1})
        content = html.escape(text[a:b].replace("\r\n", "\n").replace("\r", "\n")).replace("\n", "<br>")
        if active:
            colors = [COLORS[_color_idx(x)] for x in active]
            background = (
                colors[0]
                if len(colors) == 1
                else (
                    "linear-gradient(135deg, "
                    + ", ".join(
                        f"{c} {i * 100 / len(colors):.0f}% {(i + 1) * 100 / len(colors):.0f}%"
                        for i, c in enumerate(colors)
                    )
                    + ")"
                )
            )
            names = "、".join(_label_name(x) for x in active)
            chunks.append(
                f'<span title="{html.escape(names)}" '
                f'style="background:{background};border-radius:4px;padding:2px">{content}</span>'
            )
        else:
            chunks.append(content)

    lanes_html = _render_nested_lanes(entities) if show_table else ""
    rows = "".join(
        f"<tr><td>{html.escape(e['text'])}</td><td>{html.escape(_label_name(e['type']))}</td>"
        f"<td>{e['start']}–{e['end']}</td>"
        f"<td>{html.escape(str(e.get('canonical', '—')))}</td>"
        + (f"<td>{e['confidence']:.2f}</td></tr>" if "confidence" in e else "<td>—</td></tr>")
        for e in entities
    )
    table_html = (
        "<table><tr><th>实体</th><th>类别</th><th>位置</th><th>标准术语</th><th>置信度</th></tr>" + rows + "</table>"
        if show_table
        else ""
    )
    return (
        '<div class="entity-panel"><div style="line-height:2;font-size:18px;white-space:pre-wrap">'
        + "".join(chunks)
        + '</div><p class="muted">渐变高亮表示同一位置有多个实体类别。</p>'
        + lanes_html
        + table_html
        + "</div>"
    )


def run(text: str, custom_labels: str = "", redact_phi: bool = False):
    try:
        labels = [s.strip() for s in custom_labels.replace("，", ",").split(",") if s.strip()] or None
        result = infer_detailed(
            text,
            labels=labels,
            include_scores=True,
            include_ontology=True,
            redact_phi=bool(redact_phi),
        )
        return highlight(result), result
    except Exception as exc:
        return f'<div class="entity-panel">识别失败：{html.escape(str(exc))}</div>', {"error": str(exc)}


def _sources_html(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return '<p class="muted">本轮没有可引用的来源。</p>'
    cards = []
    for source in sources:
        title = html.escape(str(source.get("title", "未知文档")))
        location = str(source.get("file", ""))
        if source.get("section_path"):
            location += f" · {source['section_path']}"
        if source.get("page"):
            location += f" · 第 {source['page']} 页"
        if "evidence_char_start" in source:
            location += f" · 原文字符 {source['evidence_char_start']}–{source['evidence_char_end']}"
        else:
            location += f" · 片段起点 {source.get('char_start', '?')}"
        location += f" · 版本 {source.get('version', '')}"
        url = str(source.get("source_url", ""))
        link = (
            f' · <a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">查看原始出处</a>'
            if url.startswith(("https://", "http://"))
            else ""
        )
        cards.append(
            f'<div class="source-card"><b>[{int(source["rank"])}] {title}</b>{link}'
            f'<br><small>{html.escape(location)}</small><p>{html.escape(str(source.get("excerpt", "")))}</p></div>'
        )
    return "".join(cards) + '<p class="muted">检索分数不是答案置信度；原文摘录可用字符位置复核。</p>'


def _messages(record: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for turn in record["turns"]:
        messages.extend(
            ({"role": "user", "content": turn["question"]}, {"role": "assistant", "content": turn["answer"]})
        )
    return messages


def _time_local(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M")


def _choices(search: str = "", page: int = 0, favorite: bool = False):
    return [
        (f"{'★ ' if row['favorite'] else ''}{_time_local(row['updated_at'])} · {row['title']} · {row['turn_count']} 轮", row["id"])
        for row in list_conversations(search, limit=20, offset=max(0, page) * 20, favorites_only=favorite)
    ]


def send_question(question, mode, top_k, conversation_id, messages=None, pending=None):
    result = respond(question, mode, top_k, conversation_id, messages, pending)
    return (
        result["question"],
        result["messages"],
        _sources_html(result["sources"]),
        result["conversation_id"],
        result["notice"],
        result["pending"],
    )


def send_question_stream(question, mode, top_k, conversation_id, messages=None, pending=None):
    for step in respond_stream(question, mode, top_k, conversation_id, messages, pending):
        yield (
            step["question"],
            step["messages"],
            _sources_html(step["sources"]),
            step["conversation_id"],
            step["notice"],
            step["pending"],
        )


def restore_active(conversation_id):
    try:
        record = get_conversation(conversation_id)
    except STORAGE_ERRORS as exc:
        return conversation_id, [], "", f"历史暂不可读，仍可提问；回答会暂存在本页。原因：{exc}"
    if not record:
        return "", [], "", "新会话。问答将自动保存到本机。"
    last = record["turns"][-1] if record["turns"] else None
    return conversation_id, _messages(record), _sources_html(last["sources"] if last else []), "已恢复本机历史会话。"


def new_conversation(pending=None):
    note = "已开始新会话；发送第一条问题后保存。"
    if pending:
        note += f" 仍有 {len(pending)} 轮尚未保存，请点“重试保存”。"
    return "", [], "", note


def search_history(query):
    try:
        return gr.update(choices=_choices(query or ""), value=None)
    except STORAGE_ERRORS as exc:
        raise gr.Error(f"历史列表暂不可读：{exc}") from exc


def page_history(query, favorite, page, delta):
    page = max(0, int(page) + int(delta))
    try:
        options = _choices(query, page, favorite)
        if not options and page:
            page -= 1
            options = _choices(query, page, favorite)
        return gr.update(choices=options, value=None), page, f"第 {page + 1} 页 · 每页最多 20 个会话"
    except STORAGE_ERRORS as exc:
        return gr.update(), max(0, page), f"历史暂不可读：{exc}"


def show_history(conversation_id):
    try:
        record = get_conversation(conversation_id)
    except STORAGE_ERRORS as exc:
        return [], f"读取失败：{exc}", {}, "", False, gr.update(choices=[], value=None)
    if not record:
        return [], "请选择一条历史会话。", {}, "", False, gr.update(choices=[], value=None)
    return (
        _messages(record),
        f"**{record['title']}** · {_time_local(record['created_at'])} · {len(record['turns'])} 轮（北京时间）",
        record,
        record["title"],
        bool(record["favorite"]),
        gr.update(
            choices=[(f"第 {i + 1} 轮：{t['question'][:40]}", t["id"]) for i, t in enumerate(record["turns"])],
            value=record["turns"][-1]["id"] if record["turns"] else None,
        ),
    )


def update_history(conversation_id, title, favorite):
    try:
        if not rename_conversation(conversation_id, title):
            return "会话已不存在。"
        set_favorite(conversation_id, favorite)
        return "会话标题与收藏设置已保存；刷新列表即可看到。"
    except STORAGE_ERRORS as exc:
        return f"保存失败：{exc}"


def feedback_history(conversation_id, turn_id, rating, comment):
    try:
        record = get_conversation(conversation_id)
        if not record or not any(t["id"] == turn_id for t in record["turns"]):
            return "请选择要评价的一轮。"
        set_feedback(turn_id, {"未评价": 0, "有帮助": 1, "有问题": -1}[rating], comment)
        return "反馈已保存，用于后续人工评测，不会自动作为知识库证据。"
    except (KeyError, *STORAGE_ERRORS) as exc:
        return f"反馈保存失败：{exc}"


def feedback_values(conversation_id, turn_id):
    try:
        record = get_conversation(conversation_id)
        turn = next((t for t in (record or {}).get("turns", []) if t["id"] == turn_id), None)
        return (
            ({0: "未评价", 1: "有帮助", -1: "有问题"}.get(turn["feedback"], "未评价"), turn["feedback_comment"])
            if turn
            else ("未评价", "")
        )
    except STORAGE_ERRORS:
        return "未评价", ""


def continue_history(conversation_id):
    return restore_active(conversation_id)


def continue_in_ui(conversation_id):
    result = continue_history(conversation_id)
    return (*result, "已恢复；请切换到“文档问答 RAG”继续提问。" if result[0] else "请选择有效的历史会话。")


def remove_history(conversation_id, active_id, query="", favorites_only=False):
    try:
        deleted = delete_conversation(conversation_id)
    except STORAGE_ERRORS as exc:
        raise gr.Error(f"删除失败：{exc}") from exc
    if deleted and conversation_id == active_id:
        active_id = ""
    restored = restore_active(active_id)
    return (
        gr.update(choices=_choices(query, 0, favorites_only), value=None),
        [],
        "已删除所选会话。" if deleted else "请选择要删除的会话。",
        {},
        *restored,
        0,
        "第 1 页 · 每页最多 20 个会话",
    )


def export_history(conversation_id):
    try:
        record = get_conversation(conversation_id)
    except STORAGE_ERRORS as exc:
        raise gr.Error(f"导出失败：{exc}") from exc
    if not record:
        return None
    handle, path = tempfile.mkstemp(prefix="cmeee_history_", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        json.dump(record, out, ensure_ascii=False, indent=2)
    return path


def status_text() -> str:
    try:
        state = model_status()
        model = (
            f"实体模型：**{state['backend_loaded']}** "
            f"（架构：{state.get('architecture', 'default')}，请求模式：{state['backend_requested']}，设备：{state['device']}）"
        )
        if state["experimental"]:
            model += "；科室候选融合仅为验证集探索"
        if state.get("threshold_file"):
            model += "；已启用实验性分类阈值"
    except Exception as exc:
        model = f"实体模型暂不可用：{type(exc).__name__}: {exc}。请展开下方“环境检查与故障处理”查看建议。"
    try:
        index = load_index(
            os.environ.get("RAG_INDEX", "outputs/rag_index.joblib"),
            os.environ.get("KNOWLEDGE_DIR", "knowledge"),
        )
        knowledge = f"知识库：**{len(index['documents'])}** 份文档，**{len(index['passages'])}** 个检索片段"
        from src.semantic import retrieval_state

        retrieval = retrieval_state(index)
        knowledge += f"；检索：**{retrieval['used']}**"
    except Exception as exc:
        knowledge = f"知识库暂不可用：{type(exc).__name__}: {exc}。请先检查资料与索引状态，再重新建立索引。"
    return f"{model}\n\n{knowledge}"


GRADIO_MAJOR = int(gr.__version__.split(".")[0])
THEME = gr.themes.Soft(primary_hue="blue")
BLOCK_OPTIONS: dict[str, Any] = {"title": "中文医学文本分析 · 本地演示"}
if GRADIO_MAJOR < 6:
    BLOCK_OPTIONS.update(theme=THEME, css=CSS)

with gr.Blocks(**BLOCK_OPTIONS) as demo:
    gr.HTML(
        '<div class="hero"><h1>中文医学文本分析 · 2026 升级版</h1>'
        "<p>RoPE 跨度识别 / ONNX 加速 · 医学本体 + 混合检索实体图 RAG · 闭环人工复核与主动学习</p></div>"
    )
    gr.Markdown(
        "仅供学习研究，不用于临床诊断。历史记录保存在本机 `outputs/chat_history.sqlite3`，请输入演示文本，避免录入真实患者隐私资料。"
    )
    browser_value = "value" if "value" in inspect.signature(gr.BrowserState).parameters else "default_value"
    active = gr.BrowserState(
        **{browser_value: ""},
        storage_key="cmeee_active_conversation_v1",
        secret="cmeee-local-demo-history-v1",
    )
    unsaved = gr.State([])
    history_page = gr.State(0)

    with gr.Accordion("运行状态", open=False):
        status_panel = gr.Markdown("正在检查模型和知识库…")
        refresh_status = gr.Button("刷新状态", size="sm")
        refresh_status.click(status_text, outputs=status_panel)
        from .diagnostic_pages import mount_diagnostics

        mount_diagnostics()
    demo.load(status_text, outputs=status_panel)

    with gr.Tab("实体识别"):
        gr.Markdown("### 提取实体与原文位置（支持多层嵌套高亮、医学术语规范化与置信度）")
        source = gr.Textbox(
            label="输入医学文本",
            lines=5,
            max_lines=12,
            placeholder="例如：慢性胰腺炎患者出现腹痛，随后行胸部CT和HbA1c检查。",
        )
        with gr.Accordion("高级选项（隐私脱敏 / 零样本自定义标签）", open=False):
            scrub_opt = gr.Checkbox(label="推理前自动脱敏手机号/身份证/病历号", value=False)
            custom_labels = gr.Textbox(
                label="自定义实体标签（仅 MODEL_BACKEND=gliner 生效，逗号分隔）",
                placeholder="例如：疾病, 症状, 药物, 检验指标",
            )
        trigger = gr.Button("开始识别", variant="primary")
        visual = gr.HTML(label="实体高亮")
        with gr.Accordion("查看结构化 JSON", open=False):
            structured = gr.JSON(label="预测结果")
        trigger.click(run, inputs=[source, custom_labels, scrub_opt], outputs=[visual, structured])
        gr.Examples(
            examples=[
                ["患者出现持续咳嗽和发热，随后接受胸部CT与血常规检查。"],
                ["慢性胰腺炎患者出现腹痛，心内科予以阿司匹林和二甲双胍。"],
            ],
            inputs=source,
        )

    with gr.Tab("文档问答 RAG"):
        gr.Markdown(
            "### 本地知识库混合检索问答\n支持 PDF/Word/Markdown/TXT 导入、BM25 + 向量 + 医学实体图 RRF 融合、"
            "多轮指代补全与流式本地大模型草稿生成。"
        )
        chatbot_kwargs: dict[str, Any] = {"label": "当前会话", "height": 380}
        if "type" in inspect.signature(gr.Chatbot).parameters:
            chatbot_kwargs["type"] = "messages"
        chat = gr.Chatbot(**chatbot_kwargs)
        question = gr.Textbox(label="提问", placeholder="例如：CMeEE 官方使用什么评测指标？", lines=2)
        with gr.Row():
            ask_button = gr.Button("发送并保存", variant="primary")
            new_button = gr.Button("新建会话")
            retry_button = gr.Button("重试保存")
        with gr.Accordion("回答设置", open=False):
            mode = gr.Radio(
                [("本地资料回答", "extractive"), ("Ollama 流式草稿", "ollama")],
                value="extractive",
                label="回答方式",
            )
            top_k = gr.Slider(1, 5, value=3, step=1, label="检索片段数")
        feedback = gr.Markdown("问答将自动保存到本机。")
        with gr.Accordion("本轮来源与原文位置", open=False):
            source_detail = gr.HTML()
        ask_button.click(
            send_question_stream,
            inputs=[question, mode, top_k, active, chat, unsaved],
            outputs=[question, chat, source_detail, active, feedback, unsaved],
            concurrency_id="chat",
            concurrency_limit=1,
        )
        question.submit(
            send_question_stream,
            inputs=[question, mode, top_k, active, chat, unsaved],
            outputs=[question, chat, source_detail, active, feedback, unsaved],
            concurrency_id="chat",
            concurrency_limit=1,
        )
        retry_button.click(
            persist_pending,
            inputs=unsaved,
            outputs=[unsaved, feedback],
            concurrency_id="chat",
            concurrency_limit=1,
        )
        new_button.click(new_conversation, inputs=unsaved, outputs=[active, chat, source_detail, feedback])
        demo.load(restore_active, inputs=active, outputs=[active, chat, source_detail, feedback])
        gr.Examples(
            examples=[
                "项目识别哪些实体？",
                "候选分类模型的验证集 F1 是多少？",
                "CMeEE 的官方测试集成绩是多少？",
            ],
            inputs=question,
        )

    with gr.Tab("问答历史"):
        gr.Markdown("### 本机问答记录\n可按提问或回答搜索，查看每轮来源，继续对话、导出或删除。这里只适合单机个人使用。")
        with gr.Row():
            search = gr.Textbox(label="搜索提问或回答", placeholder="输入关键词后回车")
            favorites_only = gr.Checkbox(label="只看收藏", value=False)
            refresh = gr.Button("刷新列表")
        picker = gr.Dropdown(label="选择会话", choices=[], interactive=True)
        with gr.Row():
            previous_page = gr.Button("上一页", size="sm")
            next_page = gr.Button("下一页", size="sm")
        page_note = gr.Markdown("第 1 页 · 每页最多 20 个会话")
        with gr.Row():
            resume = gr.Button("继续此会话", variant="primary")
            export = gr.Button("导出 JSON")
            remove = gr.Button("删除此会话")
        archive = gr.File(label="下载所选会话", interactive=False)
        history_info = gr.Markdown("请选择一条历史会话。")
        with gr.Row():
            history_title = gr.Textbox(label="会话标题（最多 64 字）")
            favorite = gr.Checkbox(label="收藏此会话", value=False)
            save_settings = gr.Button("保存标题与收藏")
        history_chat_kwargs: dict[str, Any] = {"label": "完整问答", "height": 350}
        if "type" in inspect.signature(gr.Chatbot).parameters:
            history_chat_kwargs["type"] = "messages"
        history_chat = gr.Chatbot(**history_chat_kwargs)
        with gr.Accordion("每轮回答的模式、来源和时间", open=False):
            history_meta = gr.JSON()
        with gr.Accordion("评价一轮回答", open=False):
            feedback_turn = gr.Dropdown(label="选择轮次", choices=[], interactive=True)
            rating = gr.Radio(["未评价", "有帮助", "有问题"], value="未评价", label="回答反馈")
            comment = gr.Textbox(label="反馈说明", lines=2)
            feedback_button = gr.Button("保存反馈")
        demo.load(search_history, inputs=search, outputs=picker)
        refresh.click(
            lambda q, f: page_history(q, f, 0, 0),
            inputs=[search, favorites_only],
            outputs=[picker, history_page, page_note],
        )
        search.submit(
            lambda q, f: page_history(q, f, 0, 0),
            inputs=[search, favorites_only],
            outputs=[picker, history_page, page_note],
        )
        favorites_only.change(
            lambda q, f: page_history(q, f, 0, 0),
            inputs=[search, favorites_only],
            outputs=[picker, history_page, page_note],
        )
        previous_page.click(
            lambda q, f, p: page_history(q, f, p, -1),
            inputs=[search, favorites_only, history_page],
            outputs=[picker, history_page, page_note],
        )
        next_page.click(
            lambda q, f, p: page_history(q, f, p, 1),
            inputs=[search, favorites_only, history_page],
            outputs=[picker, history_page, page_note],
        )
        picker.change(
            show_history,
            inputs=picker,
            outputs=[history_chat, history_info, history_meta, history_title, favorite, feedback_turn],
        )
        save_settings.click(update_history, inputs=[picker, history_title, favorite], outputs=history_info)
        feedback_button.click(feedback_history, inputs=[picker, feedback_turn, rating, comment], outputs=history_info)
        feedback_turn.change(feedback_values, inputs=[picker, feedback_turn], outputs=[rating, comment])
        resume.click(continue_in_ui, inputs=picker, outputs=[active, chat, source_detail, feedback, history_info])
        export.click(export_history, inputs=picker, outputs=archive)
        remove.click(
            remove_history,
            inputs=[picker, active, search, favorites_only],
            outputs=[
                picker,
                history_chat,
                history_info,
                history_meta,
                active,
                chat,
                source_detail,
                feedback,
                history_page,
                page_note,
            ],
        )

    mount_pages(demo, highlight, status_text, status_panel, (active, chat, source_detail, feedback, unsaved))


if __name__ == "__main__":
    options: dict[str, Any] = {"server_name": "127.0.0.1"}
    if GRADIO_MAJOR >= 6:
        options.update(theme=THEME, css=CSS)
    demo.launch(**options)
