"""Validated user-data snapshots, pre-restore backup and journalled replacement."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import stat
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from src.user_state import data_lock, publish_restore, remove

from .batch_service import assert_no_active_jobs, batch_root, read_job, validate_entities
from .knowledge import KnowledgeManager

MAX_ARCHIVE = 100_000_000
MAX_UNPACKED = 300_000_000
MAX_FILES = 5000


def digest(path: str | Path) -> str:
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _safe_name(name: Any) -> bool:
    if (
        not isinstance(name, str)
        or "\\" in name
        or ":" in name
        or name.startswith("/")
        or any(p in ("", ".", "..") for p in name.split("/"))
    ):
        return False
    if name in ("history.sqlite3", "review.sqlite3", "knowledge/user_manifest.json"):
        return True
    if re.fullmatch(r"knowledge/uploads/upload_[0-9a-f]{32}\.(?:txt|md)", name):
        return True
    return bool(re.fullmatch(r"batch/[0-9a-f]{32}/(?:input\.json|records\.json|entities\.csv)", name))


class BackupManager:
    def __init__(self) -> None:
        self.knowledge = KnowledgeManager()
        self.history = Path(os.environ.get("CHAT_HISTORY_DB", "outputs/chat_history.sqlite3")).resolve()
        self.review = Path(os.environ.get("REVIEW_DB", "outputs/review.sqlite3")).resolve()
        self.batches = batch_root()
        self.backups = Path(os.environ.get("BACKUP_DIR", "outputs/backups")).resolve()
        self.backups.mkdir(parents=True, exist_ok=True)
        self.targets = [
            self.history,
            self.review,
            self.knowledge.overlay,
            self.knowledge.root / "uploads",
            self.batches,
            self.knowledge.index,
        ]
        for i, left in enumerate(self.targets):
            for right in self.targets[i + 1 :]:
                if left == right or left.is_relative_to(right) or right.is_relative_to(left):
                    raise ValueError("用户数据路径重叠，不能安全恢复")
        if any(self.backups == p or self.backups.is_relative_to(p) for p in self.targets):
            raise ValueError("备份目录不能放在被恢复的数据目录内")

    def _sqlite_copy(self, source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (
            closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=15)) as original,
            closing(sqlite3.connect(destination)) as copied,
        ):
            original.backup(copied)
            copied.execute("PRAGMA journal_mode=DELETE")

    def _database_info(self, path: Path, kind: str) -> dict[str, int]:
        if not path.exists():
            return {"records": 0}
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("备份数据库完整性检查失败")
            if db.execute("SELECT name FROM sqlite_master WHERE type IN ('trigger','view')").fetchall():
                raise ValueError("备份含不支持的数据库对象")

            if kind == "history":
                if db.execute("PRAGMA user_version").fetchone()[0] != 2:
                    raise ValueError("会话数据库版本不支持")
                columns = {r[1] for r in db.execute("PRAGMA table_info(turns)")}
                expected = {
                    "id",
                    "conversation_id",
                    "question",
                    "answer",
                    "status",
                    "mode_requested",
                    "mode_used",
                    "top_k",
                    "sources_json",
                    "knowledge_version",
                    "created_at",
                    "request_id",
                    "feedback",
                    "feedback_comment",
                    "retrieval_question",
                    "context_used",
                }
                if not expected.issubset(columns):
                    raise ValueError("会话表缺少字段")
                if not {"id", "title", "created_at", "updated_at", "favorite"}.issubset(
                    {r[1] for r in db.execute("PRAGMA table_info(conversations)")}
                ):
                    raise ValueError("会话目录缺少字段")
                unique = db.execute("SELECT sql FROM sqlite_master WHERE type='index' AND name='turns_request'").fetchone()
                if not unique or not re.search(r"WHERE\s+request_id\s+IS\s+NOT\s+NULL\s*$", unique[0], re.I):
                    raise ValueError("会话幂等约束缺失")
                if not any(row["name"] == "turns_request" and row["unique"] == 1 for row in db.execute("PRAGMA index_list(turns)")):
                    raise ValueError("会话幂等索引无效")
                if not any(
                    row["table"] == "conversations" and row["from"] == "conversation_id" and row["on_delete"] == "CASCADE"
                    for row in db.execute("PRAGMA foreign_key_list(turns)")
                ):
                    raise ValueError("会话级联约束缺失")
                for row in db.execute("SELECT question,answer,sources_json FROM turns"):
                    if (
                        not isinstance(row["question"], str)
                        or not isinstance(row["answer"], str)
                        or not isinstance(json.loads(row["sources_json"]), list)
                    ):
                        raise ValueError("会话记录格式无效")
                return {
                    "records": db.execute("SELECT count(*) FROM turns").fetchone()[0],
                    "conversations": db.execute("SELECT count(*) FROM conversations").fetchone()[0],
                }

            columns = {r[1] for r in db.execute("PRAGMA table_info(review_tasks)")}
            if not {
                "id",
                "text",
                "prediction",
                "reference",
                "proposal",
                "source",
                "error_info",
                "status",
                "note",
                "updated_at",
                "fingerprint",
            }.issubset(columns):
                raise ValueError("复核表缺少字段")
            for row in db.execute("SELECT * FROM review_tasks"):
                if (
                    not isinstance(row["text"], str)
                    or not 1 <= len(row["text"]) <= 10000
                    or row["status"] not in ("pending", "reviewed")
                ):
                    raise ValueError("复核记录格式无效")
                for name in ("prediction", "reference", "proposal"):
                    if row[name] is not None:
                        validate_entities(row["text"], json.loads(row[name]))
                json.loads(row["source"])
                json.loads(row["error_info"])
            return {
                "records": db.execute("SELECT count(*) FROM review_tasks").fetchone()[0],
                "reviewed": db.execute("SELECT count(*) FROM review_tasks WHERE status='reviewed'").fetchone()[0],
            }

    def _validate_tree(self, tree: Path) -> dict[str, int]:
        history = self._database_info(tree / "history.sqlite3", "history")
        review = self._database_info(tree / "review.sqlite3", "review")
        overlay = json.loads((tree / "knowledge/user_manifest.json").read_text(encoding="utf-8"))
        docs = overlay.get("documents")
        disabled = overlay.get("disabled_builtin_ids")
        builtin = json.loads((self.knowledge.root / "manifest.json").read_text(encoding="utf-8"))["documents"]
        ids = {d["id"] for d in builtin}
        if not isinstance(docs, list) or not isinstance(disabled, list) or any(x not in ids for x in disabled):
            raise ValueError("备份内置资料版本与当前项目不兼容")

        seen: set[str] = set()
        expected: set[str] = set()
        for doc in docs:
            relative = doc.get("file")
            doc_id = doc.get("id")
            if (
                not isinstance(doc_id, str)
                or not doc_id
                or doc_id in seen
                or doc_id in ids
                or not _safe_name("knowledge/" + str(relative))
            ):
                raise ValueError("上传资料清单无效")
            if not str(relative).startswith("uploads/") or not isinstance(doc.get("title"), str) or not 1 <= len(doc["title"]) <= 120:
                raise ValueError("上传资料标题或路径无效")
            seen.add(doc_id)
            expected.add(relative)
            path = tree / "knowledge" / relative
            if not path.exists() or path.stat().st_size > 2_000_000 or not path.read_text(encoding="utf-8").strip():
                raise ValueError("上传资料缺失、为空或过大")
        actual = {p.relative_to(tree / "knowledge").as_posix() for p in (tree / "knowledge/uploads").glob("*") if p.is_file()}
        if expected != actual:
            raise ValueError("上传资料与清单不一致")

        jobs = []
        if (tree / "batch").exists():
            for path in (tree / "batch").iterdir():
                payload, _ = read_job(path.name, tree / "batch")
                jobs.append(payload)

        return {
            "conversations": history.get("conversations", 0),
            "turns": history["records"],
            "review_tasks": review["records"],
            "reviewed": review.get("reviewed", 0),
            "documents": len(docs),
            "disabled_builtin": len(disabled),
            "batch_jobs": len(jobs),
        }

    def _pack(self, tree: Path, prefix: str = "backup") -> dict[str, Any]:
        summary = self._validate_tree(tree)
        files = {
            p.relative_to(tree).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)}
            for p in tree.rglob("*")
            if p.is_file()
        }
        if len(files) > MAX_FILES or sum(v["bytes"] for v in files.values()) > MAX_UNPACKED:
            raise ValueError("用户数据超过备份容量限制")
        manifest = {
            "format": "cmeee-user-backup-v1",
            "created_at": datetime.now(UTC).isoformat(),
            "files": files,
            "summary": summary,
            "scope": "saved user data only; no model weights or unsaved browser queue",
        }
        name = prefix + "_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8] + ".zip"
        target = self.backups / name
        temporary = target.with_suffix(".pending")
        try:
            with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=6) as archive:
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
                for fname in files:
                    archive.write(tree / fname, fname)
            if temporary.stat().st_size > MAX_ARCHIVE:
                raise ValueError("压缩后超过 100 MB，暂不支持此备份")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return {"path": str(target), "sha256": digest(target), "summary": summary, "created_at": manifest["created_at"]}

    def create(self, prefix: str = "backup") -> dict[str, Any]:
        with TemporaryDirectory(dir=self.backups, prefix="snapshot_") as tmp:
            tree = Path(tmp)
            with data_lock():
                for source, name in ((self.history, "history.sqlite3"), (self.review, "review.sqlite3")):
                    if source.exists():
                        self._sqlite_copy(source, tree / name)
                overlay = self.knowledge._read_overlay()
                base = tree / "knowledge"
                base.mkdir()
                (base / "user_manifest.json").write_text(
                    json.dumps(overlay, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                for doc in overlay.get("documents", []):
                    relative = doc.get("file")
                    if not _safe_name("knowledge/" + str(relative)) or not str(relative).startswith("uploads/"):
                        raise ValueError("上传资料路径无效")
                    source = self.knowledge.root / relative
                    if source.is_symlink():
                        raise ValueError("不支持符号链接资料")
                    destination = base / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
                if self.batches.exists():
                    for path in self.batches.iterdir():
                        if not path.is_dir() or not re.fullmatch(r"[0-9a-f]{32}", path.name):
                            continue
                        read_job(path.name, self.batches)
                        for name in ("input.json", "records.json", "entities.csv"):
                            source = path / name
                            if source.exists():
                                if source.is_symlink():
                                    raise ValueError("任务文件不能是符号链接")
                                destination = tree / "batch" / path.name / name
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copyfile(source, destination)
            return self._pack(tree, prefix)

    def _unpack(self, path: str | Path, tree: Path) -> tuple[dict[str, Any], str, dict[str, int]]:
        target = Path(path)
        if target.stat().st_size > MAX_ARCHIVE:
            raise ValueError("备份文件最多 100 MB")
        raw = target.read_bytes()
        fingerprint = sha256(raw).hexdigest()
        try:
            with ZipFile(io.BytesIO(raw)) as archive:
                infos = archive.infolist()
                names = [x.filename for x in infos]
                if len(names) != len(set(names)) or len(names) > MAX_FILES + 1 or "manifest.json" not in names:
                    raise ValueError("备份目录重复或格式错误")
                if any(x.is_dir() or (x.flag_bits & 1) or stat.S_ISLNK(x.external_attr >> 16) for x in infos):
                    raise ValueError("备份含不支持的文件类型")
                if sum(x.file_size for x in infos) > MAX_UNPACKED or archive.getinfo("manifest.json").file_size > 2_000_000:
                    raise ValueError("解压容量超过限制")
                manifest = json.loads(archive.read("manifest.json"))
                if manifest.get("format") != "cmeee-user-backup-v1" or not isinstance(manifest.get("files"), dict):
                    raise ValueError("不支持的备份格式")
                files = manifest["files"]
                if set(names) != (set(files) | {"manifest.json"}) or "knowledge/user_manifest.json" not in files:
                    raise ValueError("备份文件清单不完整")
                for name, expected in files.items():
                    if not _safe_name(name) or not isinstance(expected, dict):
                        raise ValueError("备份路径或文件说明无效")
                    info = archive.getinfo(name)
                    if info.file_size != expected.get("bytes"):
                        raise ValueError("备份文件大小不一致")
                    data = archive.read(name)
                    if sha256(data).hexdigest() != expected.get("sha256"):
                        raise ValueError("备份文件校验失败")
                    destination = tree / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(data)
        except (BadZipFile, UnicodeError, KeyError, TypeError, sqlite3.Error) as exc:
            raise ValueError("备份损坏或内容无效") from exc
        try:
            summary = self._validate_tree(tree)
        except (OSError, KeyError, TypeError, sqlite3.Error) as exc:
            raise ValueError("备份数据结构无效或文件不完整") from exc
        return manifest, fingerprint, summary

    def inspect(self, path: str | Path) -> dict[str, Any]:
        with data_lock(), TemporaryDirectory(dir=self.backups, prefix="inspect_") as tmp:
            manifest, fingerprint, summary = self._unpack(path, Path(tmp))
            return {"sha256": fingerprint, "created_at": manifest["created_at"], "summary": summary}

    def restore(self, path: str | Path, expected_sha256: str, confirmed: bool = False) -> dict[str, Any]:
        if confirmed is not True:
            raise ValueError("请先校验备份并确认覆盖当前已保存数据")
        with data_lock(), TemporaryDirectory(dir=self.backups, prefix="restore_") as tmp:
            assert_no_active_jobs(self.batches)
            tree = Path(tmp)
            _, fingerprint, summary = self._unpack(path, tree)
            if fingerprint != expected_sha256:
                raise ValueError("备份在预览后已变化，请重新校验")

            kb = tree / "knowledge"
            builtin = json.loads((self.knowledge.root / "manifest.json").read_text(encoding="utf-8"))
            (kb / "manifest.json").write_text(json.dumps(builtin, ensure_ascii=False), encoding="utf-8")
            for doc in builtin["documents"]:
                source = (self.knowledge.root / doc["file"]).resolve()
                if not source.is_relative_to(self.knowledge.root):
                    raise ValueError("内置资料路径无效")
                destination = kb / doc["file"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)

            from src.rag_index import build_index

            rebuilt = tree / "trusted_index.joblib"
            build_index(kb, rebuilt, semantic_model=self.knowledge.semantic)

            try:
                auto = self.create(prefix="before_restore")
                auto["raw_copy"] = False
            except (ValueError, sqlite3.DatabaseError) as exc:
                auto = self._raw_safety_copy(str(exc))

            (kb / "uploads").mkdir(exist_ok=True)
            (tree / "batch").mkdir(exist_ok=True)
            for job in (tree / "batch").iterdir():
                p = job / "records.json"
                data = json.loads(p.read_text(encoding="utf-8"))
                if data["metadata"].get("state") in ("running", "queued"):
                    data["metadata"]["state"] = "interrupted"
                p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

            sources = [
                tree / "history.sqlite3",
                tree / "review.sqlite3",
                kb / "user_manifest.json",
                kb / "uploads",
                tree / "batch",
                rebuilt,
            ]
            entries: list[dict[str, Any]] = []
            try:
                for target, source in zip(self.targets, sources, strict=True):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.is_symlink():
                        raise ValueError("恢复目标不能是符号链接")
                    tag = uuid4().hex
                    staged = target.with_name("." + target.name + ".restore-new-" + tag)
                    old = target.with_name("." + target.name + ".restore-old-" + tag)
                    entries.append({"target": str(target), "staged": str(staged), "old": str(old), "existed": target.exists()})
                    if source.exists():
                        if source.is_dir():
                            shutil.copytree(source, staged)
                        else:
                            shutil.copyfile(source, staged)

                for database in (self.history, self.review):
                    if any(Path(str(database) + suffix).exists() for suffix in ("-wal", "-shm")):
                        try:
                            with closing(sqlite3.connect(database, timeout=15)) as db:
                                if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] != 0:
                                    raise ValueError("数据库仍被其他进程占用，请停止其他服务后恢复")
                        except sqlite3.DatabaseError:
                            if not auto["raw_copy"]:
                                raise
                    for suffix in ("-wal", "-shm"):
                        side = Path(str(database) + suffix)
                        tag = uuid4().hex
                        entries.append(
                            {
                                "target": str(side),
                                "staged": str(side.with_name("." + side.name + ".restore-new-" + tag)),
                                "old": str(side.with_name("." + side.name + ".restore-old-" + tag)),
                                "existed": side.exists(),
                            }
                        )
                publish_restore(entries)
            finally:
                for entry in entries:
                    remove(entry["staged"])
            return {
                "summary": summary,
                "automatic_backup": auto["path"],
                "automatic_backup_is_raw": auto["raw_copy"],
                "restored_sha256": fingerprint,
            }

    def _raw_safety_copy(self, reason: str) -> dict[str, Any]:
        with TemporaryDirectory(dir=self.backups, prefix="safety_") as tmp:
            tree = Path(tmp)
            pairs: list[tuple[Path, str]] = []
            for source, name in ((self.history, "history.sqlite3"), (self.review, "review.sqlite3")):
                for suffix in ("", "-wal", "-shm"):
                    path = Path(str(source) + suffix)
                    if path.exists():
                        pairs.append((path, name + suffix))
            if self.knowledge.overlay.exists():
                pairs.append((self.knowledge.overlay, "knowledge/user_manifest.json"))
            for source, prefix in ((self.knowledge.root / "uploads", "knowledge/uploads"), (self.batches, "batch")):
                if source.exists():
                    for path in source.rglob("*"):
                        if path.is_symlink():
                            raise ValueError("原数据中含符号链接，不能安全创建恢复前副本")
                        if path.is_file() and ".job_locks" not in path.parts:
                            pairs.append((path, prefix + "/" + path.relative_to(source).as_posix()))
            if len(pairs) > MAX_FILES or sum(p.stat().st_size for p, _ in pairs) > MAX_UNPACKED:
                raise ValueError("原数据超过自动副本容量限制，恢复已停止")
            for source, name in pairs:
                if source.is_symlink():
                    raise ValueError("原文件不能是符号链接")
                destination = tree / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            files = {name: {"bytes": (tree / name).stat().st_size, "sha256": digest(tree / name)} for _, name in pairs}
            target = self.backups / ("before_restore_raw_" + uuid4().hex + ".zip")
            temporary = target.with_suffix(".pending")
            try:
                with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
                    archive.writestr(
                        "manifest.json",
                        json.dumps(
                            {"format": "cmeee-user-safety-copy-v1", "restorable": False, "reason": reason, "files": files},
                            ensure_ascii=False,
                        ),
                    )
                    for name in files:
                        archive.write(tree / name, name)
                if temporary.stat().st_size > MAX_ARCHIVE:
                    raise ValueError("原文件副本超过 100 MB，恢复已停止")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            return {"path": str(target), "raw_copy": True}

    def list_saved(self) -> list[str]:
        return [
            p.name
            for p in sorted(self.backups.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not p.is_symlink()
        ][:100]

    def saved_path(self, name: str) -> str:
        if not isinstance(name, str) or Path(name).name != name or name not in self.list_saved():
            raise ValueError("备份不存在")
        return str(self.backups / name)
