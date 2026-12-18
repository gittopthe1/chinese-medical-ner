"""Visual human review workbench. Stored originals are never read from UI inputs."""
from __future__ import annotations

import json

import gradio as gr

from . import review_editor as editor
from .batch_service import LABELS
from .review_service import ReviewStore

READ_ONLY_JS = """() => {
  const apply = () => {
    const root = document.querySelector('gradio-app')?.shadowRoot || document;
    const box = root.querySelector('#review-original-text textarea');
    if (box && !box.readOnly) { box.readOnly = true; box.setAttribute('aria-readonly','true'); }
  };
  apply();
  const observer = new MutationObserver(apply);
  observer.observe(document.body, {childList:true,subtree:true});
  const shadow = document.querySelector('gradio-app')?.shadowRoot;
  if (shadow) observer.observe(shadow,{childList:true,subtree:true});
}"""


def span_inputs_js(start_index: int, end_index: int, input_count: int) -> str:
    return (
        """(...args) => {
      const root = document.querySelector('gradio-app')?.shadowRoot || document;
      const number = (id) => {
        const s = root.querySelector(id + ' input')?.value;
        return s === '' || s === undefined ? null : Number(s);
      };
      args[__START__] = number('#review-start');
      args[__END__] = number('#review-end');
      return args.slice(0, __COUNT__);
    }"""
        .replace("__START__", str(start_index))
        .replace("__END__", str(end_index))
        .replace("__COUNT__", str(input_count))
    )


def stats_view() -> str:
    try:
        s = ReviewStore().summary()
        codes = " · ".join(f"{k} {v}" for k, v in sorted(s["error_codes"].items())) or "暂无差异记录"
        kinds = " · ".join(f"{LABELS[k]} {v}" for k, v in sorted(s["kinds"].items())) or "暂无类别记录"
        return (
            f"**全部复核项 {s['total']} · 待复核 {s['pending']} · 已复核 {s['reviewed']} · 进度 {s['fraction']:.0%}**\n\n"
            f"差异涉及记录：{codes}  \n类别涉及记录：{kinds}  \n每条记录在同一差异/类别下只计一次；此处是处理进度，不是模型正确率。"
        )
    except Exception as exc:
        return f"统计暂不可读：{exc}"


def save_and_next(store, draft, note, status="all", code="all", kind="all"):
    """Keep the committed revision even if next-item lookup fails after saving."""
    saved = editor.save(store, draft, note, True)
    try:
        rows = store.list("pending", code, kind)
        return (
            editor.from_row(rows[0]) if rows else saved,
            ("已保存并载入下一待复核项。" if rows else "已保存；当前筛选下没有待复核项。"),
            rows,
        )
    except Exception as exc:
        return saved, f"本项已保存；读取下一项失败：{exc}", None


def mount_editor(demo, picker, code_filter, kind_filter, status_filter, highlight):
    state = gr.State(None)
    stats = gr.Markdown(elem_id="review-stats")
    with gr.Row():
        load_button = gr.Button("载入所选复核项", variant="primary", elem_id="review-load")
        discard = gr.Button("放弃并重载本项", elem_id="review-discard")
    gr.Markdown("在原文中拖选实体，再选择类别并添加；点击下方实体行可修改边界或删除。位置从 0 开始，包含终点。切换列表选择不会替换当前草稿。")
    raw = gr.Textbox(label="完整原文（只读，可拖选）", lines=4, interactive=True, elem_id="review-original-text")
    with gr.Row():
        with gr.Column():
            gr.Markdown("**原始预测**")
            original_visual = gr.HTML(elem_id="review-original-visual")
        with gr.Column():
            gr.Markdown("**当前修订提案**")
            proposal_visual = gr.HTML(elem_id="review-proposal-visual")
    table = gr.Dataframe(
        headers=["实体", "类别", "起点", "终点"],
        datatype=["str", "str", "number", "number"],
        interactive=False,
        label="实体列表（点击一行编辑）",
        elem_id="review-entity-table",
    )
    selected = gr.Dropdown(choices=[], label="选择要修改或删除的实体", interactive=True, elem_id="review-entity-picker")
    with gr.Row():
        start = gr.Number(label="起点（包含）", precision=0, value=0, elem_id="review-start")
        end = gr.Number(label="终点（包含）", precision=0, value=0, elem_id="review-end")
        kind = gr.Dropdown([(v, k) for k, v in LABELS.items()], value="sym", label="实体类别", elem_id="review-kind")
    selection = gr.Textbox(label="当前范围文字", interactive=False, elem_id="review-selected-text")
    with gr.Row():
        preview = gr.Button("预览当前范围", size="sm")
        left_less = gr.Button("起点 −1", size="sm")
        left_more = gr.Button("起点 +1", size="sm")
        right_less = gr.Button("终点 −1", size="sm")
        right_more = gr.Button("终点 +1", size="sm")
    with gr.Row():
        add_button = gr.Button("添加实体", variant="primary", elem_id="review-add")
        update_button = gr.Button("更新所选实体", elem_id="review-update")
        delete_button = gr.Button("删除所选实体", elem_id="review-delete")
        undo_button = gr.Button("撤销", interactive=False, elem_id="review-undo")
        redo_button = gr.Button("重做", interactive=False, elem_id="review-redo")
    with gr.Accordion("提案来源与高级 JSON 编辑", open=False):
        gr.Markdown("可显式用原始预测或参考标签替换提案。撤销/重做仅保留本页最近 20 次未保存的实体修改，保存或重新载入后重置。")
        with gr.Row():
            seed_pred = gr.Button("以原始预测替换提案")
            seed_ref = gr.Button("以参考标签替换提案")
        proposal_json = gr.Textbox(label="JSON 实体数组", lines=6, value="[]")
        apply_json = gr.Button("将 JSON 应用到草稿")
    note = gr.Textbox(label="复核备注", lines=2, max_length=2000, elem_id="review-note")
    with gr.Row():
        save_draft = gr.Button("保存草稿（保持待复核）", elem_id="review-save-draft")
        save_reviewed = gr.Button("保存并标记已复核", variant="primary", elem_id="review-save")
        next_button = gr.Button("保存并载入下一待复核项", elem_id="review-save-next")
    notice = gr.Markdown("请从列表选择并载入复核项。", elem_id="review-editor-notice")
    gr.Markdown("先点击“将 JSON 应用到草稿”才会采纳高级编辑内容。保存草稿后再关闭或刷新页面；未保存修改和撤销记录只保存在当前页面。")
    with gr.Accordion("原始预测、参考标签、差异与来源（只读）", open=False):
        original = gr.JSON()

    common = [state, proposal_visual, table, selected, undo_button, redo_button, proposal_json, notice]
    load_outputs = common + [raw, original_visual, original, note, start, end, kind, selection]
    serial = {"concurrency_id": "review-editor", "concurrency_limit": 1}

    def render(draft, message):
        entities = draft["entities"]
        return (
            draft,
            highlight({"text": draft["text"], "entities": entities}, False),
            [[e["text"], LABELS[e["type"]], e["start"], e["end"]] for e in entities],
            gr.update(
                choices=[(f"{i + 1} · {e['text']} · {LABELS[e['type']]} · {e['start']}–{e['end']}", str(i)) for i, e in enumerate(entities)],
                value=None,
            ),
            gr.update(interactive=bool(draft["undo"])),
            gr.update(interactive=bool(draft["redo"])),
            json.dumps(entities, ensure_ascii=False, indent=2),
            message,
        )

    def loaded(draft, message):
        return (
            *render(draft, message),
            editor.display_mapping(draft["text"])[0],
            highlight({"text": draft["text"], "entities": draft["prediction"]}, False),
            {
                "原始预测": draft["prediction"],
                "参考标签": draft["reference"],
                "差异": draft["error_info"],
                "来源": draft["source"],
            },
            draft["base_note"],
            0,
            0,
            "sym",
            "",
        )

    def failure(exc, count):
        result = [gr.update() for _ in range(count)]
        result[7] = f"未完成：{exc}"
        return tuple(result)

    def load_ui(task_id, draft, current_note):
        try:
            return loaded(editor.load(ReviewStore(), task_id, draft, current_note), "已载入；修改仅写入修订提案。")
        except Exception as exc:
            return failure(exc, len(load_outputs))

    def discard_ui(draft):
        try:
            return loaded(editor.load(ReviewStore(), editor.require(draft)["task_id"], discard=True), "已放弃未保存修改，并重载本项。")
        except Exception as exc:
            return failure(exc, len(load_outputs))

    load_button.click(load_ui, [picker, state, note], load_outputs, api_name="review_load", **serial)
    discard.click(discard_ui, state, load_outputs, api_name="review_discard", **serial)
    demo.load(None, js=READ_ONLY_JS)
    demo.load(stats_view, outputs=stats)

    def select_text(draft, evt: gr.SelectData):
        try:
            text = editor.require(draft)["text"]
            if not evt.value or (isinstance(evt.index, list | tuple) and len(evt.index) == 2 and evt.index[0] == evt.index[1]):
                return gr.update(), gr.update(), gr.update()
            a, b = editor.browser_span(text, evt.index, evt.value)
            return a, b, editor.display_mapping(text[a : b + 1])[0]
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    raw.select(select_text, state, [start, end, selection], api_name="review_select_text", trigger_mode="always_last", **serial)

    def fields(draft, index):
        if index is None:
            return (gr.update(),) * 4
        _, e = editor.selected_entity(draft, index)
        return e["start"], e["end"], e["type"], editor.display_mapping(e["text"])[0]

    selected.input(fields, [state, selected], [start, end, kind, selection], **serial)

    def select_row(draft, evt: gr.SelectData):
        index = evt.index[0] if isinstance(evt.index, list | tuple) else evt.index
        return str(index), *fields(draft, str(index))

    table.select(select_row, state, [selected, start, end, kind, selection], api_name="review_select_row", trigger_mode="always_last", **serial)

    def preview_ui(draft, a, b, delta_a=0, delta_b=0):
        text = editor.require(draft)["text"]
        a = editor.position(a) + delta_a
        b = editor.position(b) + delta_b
        e = editor.field_span(text, a, b, "sym")
        return a, b, editor.display_mapping(e["text"])[0]

    preview.click(preview_ui, [state, start, end], [start, end, selection], js=span_inputs_js(1, 2, 3), **serial)
    for button, da, db in [(left_less, -1, 0), (left_more, 1, 0), (right_less, 0, -1), (right_more, 0, 1)]:

        def nudge(draft, a, b, da=da, db=db):
            return preview_ui(draft, a, b, da, db)

        button.click(nudge, [state, start, end], [start, end, selection], js=span_inputs_js(1, 2, 3), **serial)

    def change_ui(fn, draft, *args):
        try:
            changed = fn(draft, *args)
            return (*render(changed, "草稿已修改，尚未保存。"), gr.update())
        except Exception as exc:
            return (*failure(exc, len(common)), gr.update())

    def add_ui(draft, a, b, k):
        result = change_ui(editor.add, draft, a, b, k)
        if result[0] is not None and isinstance(result[0], dict) and "task_id" in result[0]:
            return (*result[:8], editor.display_mapping(draft["text"][editor.position(a) : editor.position(b) + 1])[0])
        return result

    def update_ui(draft, index, a, b, k):
        result = change_ui(editor.update, draft, index, a, b, k)
        if isinstance(result[0], dict) and "task_id" in result[0]:
            return (*result[:8], editor.display_mapping(draft["text"][editor.position(a) : editor.position(b) + 1])[0])
        return result

    add_button.click(add_ui, [state, start, end, kind], common + [selection], api_name="review_add", js=span_inputs_js(1, 2, 4), **serial)
    update_button.click(
        update_ui,
        [state, selected, start, end, kind],
        common + [selection],
        api_name="review_update",
        js=span_inputs_js(2, 3, 5),
        **serial,
    )
    delete_button.click(lambda d, i: change_ui(editor.delete, d, i), [state, selected], common + [selection], api_name="review_delete", **serial)
    seed_pred.click(lambda d: change_ui(editor.seed, d, "prediction"), state, common + [selection], **serial)
    seed_ref.click(lambda d: change_ui(editor.seed, d, "reference"), state, common + [selection], **serial)
    apply_json.click(lambda d, p: change_ui(editor.import_json, d, p), [state, proposal_json], common + [selection], **serial)

    def undo_ui(draft, redo=False):
        try:
            return render(editor.undo(draft, redo), "草稿已重做，尚未保存。" if redo else "草稿已撤销，尚未保存。")
        except Exception as exc:
            return failure(exc, len(common))

    undo_button.click(undo_ui, state, common, api_name="review_undo", **serial)
    redo_button.click(lambda d: undo_ui(d, True), state, common, api_name="review_redo", **serial)

    def save_ui(draft, current_note, reviewed):
        try:
            return render(
                editor.save(ReviewStore(), draft, current_note, reviewed),
                "已保存并标记已复核。" if reviewed else "草稿已保存，状态为待复核。",
            )
        except Exception as exc:
            return failure(exc, len(common))

    for button, reviewed, name in [(save_draft, False, "review_save_draft"), (save_reviewed, True, "review_save")]:

        def persist(draft, current_note, reviewed=reviewed):
            return save_ui(draft, current_note, reviewed)

        button.click(persist, [state, note], common, api_name=name, **serial).then(stats_view, outputs=stats)

    def next_ui(draft, current_note, status, code, kind):
        try:
            next_draft, message, _ = save_and_next(ReviewStore(), draft, current_note, status, code, kind)
            return (*loaded(next_draft, message), gr.update(), stats_view())
        except Exception as exc:
            return (*failure(exc, len(load_outputs)), gr.update(), gr.update())

    next_button.click(
        next_ui,
        [state, note, status_filter, code_filter, kind_filter],
        load_outputs + [picker, stats],
        api_name="review_save_next",
        **serial,
    )

    def reset(success):
        if not success:
            return tuple(gr.update() for _ in load_outputs)
        return (
            None,
            "",
            [],
            gr.update(choices=[], value=None),
            gr.update(interactive=False),
            gr.update(interactive=False),
            "[]",
            "数据已恢复，请重新选择并载入复核项。",
            "",
            "",
            {},
            "",
            0,
            0,
            "sym",
            "",
        )

    return {"state": state, "note": note, "stats": stats, "reset": reset, "outputs": load_outputs}
