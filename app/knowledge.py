"""Transactional, reversible local document management (.txt, .md, .pdf, .docx)."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from src.document_parser import ALLOWED_EXTENSIONS, TEXT_EXTENSIONS, parse_document
from src.knowledge_state import knowledge_lock, knowledge_read_lock
from src.rag_index import build_index, read_sources


def atomic_bytes(path: str | Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)


class KnowledgeManager:
    def __init__(
        self,
        root: str | Path | None = None,
        index: str | Path | None = None,
        semantic_model: str | Path | None = None,
    ) -> None:
        self.root = Path(root or os.environ.get("KNOWLEDGE_DIR", "knowledge")).resolve()
        self.index = Path(index or os.environ.get("RAG_INDEX", "outputs/rag_index.joblib")).resolve()
        model = Path(semantic_model or os.environ.get("RAG_EMBEDDING_DIR", "models/bge-small-zh-v1.5"))
        self.semantic = str(model.resolve()) if (model / "config.json").exists() else None
        self.overlay = self.root / "user_manifest.json"

    def preview(self, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise ValueError("仅支持 TXT、Markdown、PDF 或 DOCX")
        limit = 2_000_000 if suffix in TEXT_EXTENSIONS else 20_000_000
        if target.stat().st_size > limit:
            raise ValueError("文件超过大小限制（TXT/MD 最多 2 MB，PDF/DOCX 最多 20 MB）")
        text = parse_document(target)
        if not text or "\0" in text:
            raise ValueError("文件为空或含无效字符")
        return {"text": text, "characters": len(text), "sha256": sha256(text.encode("utf-8")).hexdigest()}

    def _read_overlay(self) -> dict[str, Any]:
        if self.overlay.exists():
            return json.loads(self.overlay.read_text(encoding="utf-8"))
        return {"documents": [], "disabled_builtin_ids": []}

    def catalog(self) -> list[dict[str, Any]]:
        with knowledge_read_lock(str(self.index)):
            builtin = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))["documents"]
            overlay = self._read_overlay()
            disabled = overlay.get("disabled_builtin_ids", [])
            return [
                dict(x, origin="builtin", enabled=x["id"] not in disabled) for x in builtin
            ] + [dict(x, origin="uploaded", enabled=True) for x in overlay.get("documents", [])]

    def text(self, doc_id: str) -> str:
        with knowledge_read_lock(str(self.index)):
            row = next((r for r in self.catalog() if r["id"] == doc_id), None)
            if row is None:
                raise ValueError("文档不存在")
            path = (self.root / row["file"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("文档路径无效")
            return parse_document(path)

    def _publish(self, overlay: dict[str, Any]) -> None:
        previous = self.overlay.read_bytes() if self.overlay.exists() else None
        temporary = self.index.with_name(self.index.name + "." + uuid4().hex + ".pending")
        try:
            atomic_bytes(self.overlay, json.dumps(overlay, ensure_ascii=False, indent=2).encode("utf-8"))
            build_index(self.root, temporary, semantic_model=self.semantic)
            os.replace(temporary, self.index)
        except BaseException:
            if previous is None:
                self.overlay.unlink(missing_ok=True)
            else:
                atomic_bytes(self.overlay, previous)
            raise
        finally:
            temporary.unlink(missing_ok=True)
            Path(str(temporary) + ".lock").unlink(missing_ok=True)

    def import_document(
        self,
        path: str | Path,
        title: str,
        source_url: str = "",
        version: str = "",
    ) -> dict[str, Any]:
        item = self.preview(path)
        title = str(title).strip()
        source_url = str(source_url).strip()
        version = str(version).strip()
        if not 1 <= len(title) <= 120:
            raise ValueError("标题须为 1–120 字")
        if len(version) > 80:
            raise ValueError("版本最多 80 字")
        if source_url and (
            len(source_url) > 1000
            or urlparse(source_url).scheme not in ("http", "https")
            or not urlparse(source_url).netloc
        ):
            raise ValueError("来源地址须为 HTTP(S) 链接")

        with knowledge_lock(str(self.index)):
            for doc in read_sources(self.root):
                if doc["sha256"] == item["sha256"]:
                    return {"id": doc["id"], "duplicate": True}
            doc_id = "upload_" + uuid4().hex
            # Store extracted UTF-8 Markdown/text for portable single-file backup & exact char provenance.
            ext = ".md" if Path(path).suffix.lower() in (".md", ".pdf", ".docx") else ".txt"
            relative = f"uploads/{doc_id}{ext}"
            target = self.root / relative
            atomic_bytes(target, item["text"].encode("utf-8"))
            overlay = self._read_overlay()
            overlay.setdefault("documents", []).append(
                {
                    "id": doc_id,
                    "title": title,
                    "file": relative,
                    "source_url": source_url,
                    "version": version,
                    "updated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                }
            )
            try:
                self._publish(overlay)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            return {"id": doc_id, "duplicate": False}

    def remove(self, doc_id: str) -> None:
        with knowledge_lock(str(self.index)):
            row = next((r for r in self.catalog() if r["id"] == doc_id), None)
            if not row:
                raise ValueError("文档不存在")
            overlay = self._read_overlay()
            if row["origin"] == "builtin":
                overlay["disabled_builtin_ids"] = sorted(
                    set(overlay.get("disabled_builtin_ids", [])) | {doc_id}
                )
            else:
                overlay["documents"] = [r for r in overlay["documents"] if r["id"] != doc_id]
            self._publish(overlay)
            if row["origin"] == "uploaded":
                (self.root / row["file"]).unlink(missing_ok=True)

    def restore_builtin(self, doc_id: str) -> None:
        with knowledge_lock(str(self.index)):
            if not any(r["id"] == doc_id and r["origin"] == "builtin" for r in self.catalog()):
                raise ValueError("请选择内置文档")
            overlay = self._read_overlay()
            overlay["disabled_builtin_ids"] = [
                x for x in overlay.get("disabled_builtin_ids", []) if x != doc_id
            ]
            self._publish(overlay)

    def rebuild(self) -> dict[str, Any]:
        return build_index(self.root, self.index, semantic_model=self.semantic)
