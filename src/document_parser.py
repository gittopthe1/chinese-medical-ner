"""Multi-format medical document parser (.txt, .md, .pdf, .docx) and parent-child chunker."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

TEXT_EXTENSIONS = {".txt", ".md"}
RICH_EXTENSIONS = {".pdf", ".docx"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | RICH_EXTENSIONS


def parse_document(path: str | Path) -> str:
    """Extract clean UTF-8 text/Markdown from .txt, .md, .pdf, or .docx files."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"不支持的文档格式 {suffix}；仅支持 .txt、.md、.pdf、.docx")

    if suffix in TEXT_EXTENSIONS:
        raw = target.read_text(encoding="utf-8-sig")
        return raw.replace("\r\n", "\n").replace("\r", "\n").strip()

    if suffix == ".pdf":
        return _parse_pdf(target).strip()

    return _parse_docx(target).strip()


def _parse_pdf(path: Path) -> str:
    # Prefer Docling if explicitly installed for complex layouts; otherwise use PyMuPDF (fast, local).
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("解析 PDF 需要 PyMuPDF：pip install PyMuPDF") from exc

    pages: list[str] = []
    with fitz.open(str(path)) as doc:
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text").replace("\r\n", "\n").replace("\r", "\n").strip()
            if text:
                pages.append(f"<!-- page:{page_num} -->\n{text}")
    return "\n\n".join(pages)


def _parse_docx(path: Path) -> str:
    try:
        import docx
    except ImportError as exc:
        raise ImportError("解析 Word 文档需要 python-docx：pip install python-docx") from exc

    document = docx.Document(str(path))
    blocks: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading 1" in style_name or style_name == "title":
            blocks.append(f"# {text}")
        elif "heading 2" in style_name:
            blocks.append(f"## {text}")
        elif "heading 3" in style_name:
            blocks.append(f"### {text}")
        else:
            blocks.append(text)
    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [re.sub(r"\s+", " ", cell.text.strip()) for cell in row.cells]
            rows.append("| " + " | ".join(cells) + " |")
        if rows:
            if len(rows) > 1:
                cols = rows[0].count("|") - 1
                rows.insert(1, "| " + " | ".join(["---"] * max(1, cols)) + " |")
            blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


def _heading_at(text: str, pos: int) -> str:
    """Resolve active Markdown heading breadcrumb at character offset `pos`."""
    scan_end = pos
    while scan_end < len(text) and (scan_end == 0 or text[scan_end - 1] == "\n"):
        line_end = text.find("\n", scan_end)
        if line_end == -1:
            line_end = len(text)
        line = text[scan_end:line_end].strip()
        if not line or re.match(r"^#{1,4}\s+.+$", line):
            scan_end = line_end + 1
            continue
        break
    prefix = text[: min(len(text), max(pos, scan_end))]
    levels: dict[int, str] = {}
    for line in prefix.splitlines():
        match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if match:
            level = len(match.group(1))
            levels[level] = match.group(2).strip()
            for deeper in list(levels):
                if deeper > level:
                    del levels[deeper]
    return " > ".join(levels[lvl] for lvl in sorted(levels))


def _page_at(text: str, pos: int) -> int | None:
    matches = list(re.finditer(r"<!--\s*page:(\d+)\s*-->", text[:pos]))
    return int(matches[-1].group(1)) if matches else None


def chunk_document(
    text: str,
    size: int = 450,
    overlap: int = 80,
    parent_size: int = 1200,
) -> list[dict[str, Any]]:
    """Split text into sentence-aligned child chunks with enclosing parent context and exact offsets."""
    if size <= overlap or overlap < 0:
        raise ValueError("chunk_size 必须大于 overlap")
    text = text.strip()
    if not text:
        return []

    items: list[dict[str, Any]] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            breaks = [m.end() for m in re.finditer(r"\n\n|[。！？]", text[start:end])]
            usable = [b for b in breaks if b >= size // 2]
            if usable:
                end = start + usable[-1]

        chunk_text = text[start:end]
        half_pad = max(0, (parent_size - (end - start)) // 2)
        p_start = max(0, start - half_pad)
        p_end = min(len(text), end + half_pad)
        if p_start > 0:
            prev_break = text.rfind("\n\n", max(0, p_start - 120), p_start + 80)
            if prev_break >= 0:
                p_start = prev_break + 2
        if p_end < len(text):
            next_break = text.find("\n\n", max(end, p_end - 80), min(len(text), p_end + 120))
            if next_break >= 0:
                p_end = next_break

        items.append(
            {
                "char_start": start,
                "char_end": end - 1,
                "text": chunk_text,
                "section_path": _heading_at(text, start),
                "page": _page_at(text, start),
                "parent_start": p_start,
                "parent_end": p_end - 1,
                "parent_text": text[p_start:p_end],
            }
        )
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        boundary = re.search(r"\n\n|[。！？]", text[next_start:end])
        start = next_start + boundary.end() if boundary else end
    return items
