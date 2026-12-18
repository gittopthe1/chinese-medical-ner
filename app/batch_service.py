"""Bounded batch jobs; partial snapshots survive cancellation."""
from __future__ import annotations

import csv
import io
import json
import os
import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

from filelock import FileLock, Timeout

from src.data import TYPES
from src.user_state import data_lock, read_guarded

from .knowledge import atomic_bytes

LABELS = dict(
    zip(TYPES, ("疾病", "临床表现", "药物", "医疗设备", "医疗程序", "身体", "检验项目", "微生物", "科室"), strict=True)
)


def validate_entities(text: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(entities, list):
        raise ValueError("entities 必须为数组")
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for e in entities:
        if not isinstance(e, dict):
            raise ValueError("实体必须为对象")
        a = e.get("start", e.get("start_idx"))
        b = e.get("end", e.get("end_idx"))
        kind = e.get("type")
        word = e.get("text", e.get("entity"))
        if type(a) is not int or type(b) is not int or kind not in TYPES or not 0 <= a <= b < len(text) or text[a : b + 1] != word:
            raise ValueError("实体类别、文字或闭区间位置无效")
        key = (kind, a, b)
        if key in seen:
            raise ValueError("实体重复")
        seen.add(key)
        output.append({"text": word, "type": kind, "start": a, "end": b})
    return sorted(output, key=lambda e: (e["start"], e["end"], e["type"]))


def read_batch(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if target.stat().st_size > 2_000_000:
        raise ValueError("文件最多 2 MB")
    content = target.read_text(encoding="utf-8-sig")
    if target.suffix.lower() == ".txt":
        rows = [{"text": s} for s in content.splitlines() if s.strip()]
    elif target.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(content))
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError("CSV 必须含 text 列，可含 id 列")
        rows = list(reader)
    else:
        raise ValueError("仅支持 TXT 或 CSV")
    if not 1 <= len(rows) <= 200:
        raise ValueError("每批须为 1–200 条")
    output = []
    for i, row in enumerate(rows, 1):
        text = row.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 10000 or "\0" in text:
            raise ValueError(f"第 {i} 行须为 1–10000 字非空文本")
        output.append({"row_index": i, "id": str(row.get("id") or i), "text": text})
    return output


def csv_safe(value: Any) -> str:
    s = str(value)
    return "'" + s if s.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) or s.startswith(("\t", "\r")) else s


def batch_root(root: str | Path | None = None) -> Path:
    return Path(root or os.environ.get("BATCH_DIR", "outputs/batches")).resolve()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _job_dir(job_id: str, root: str | Path | None = None) -> Path:
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("任务编号无效")
    directory = batch_root(root) / job_id
    if directory.is_symlink():
        raise ValueError("任务路径无效")
    return directory


def job_lock(job_id: str, root: str | Path | None = None) -> FileLock:
    path = batch_root(root) / ".job_locks" / (job_id + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path), timeout=0, thread_local=False)


def is_active(job_id: str, root: str | Path | None = None) -> bool:
    lock = job_lock(job_id, root)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    else:
        lock.release()
        return False


def assert_no_active_jobs(root: str | Path | None = None) -> None:
    base = batch_root(root)
    if base.exists():
        for path in base.iterdir():
            if re.fullmatch(r"[0-9a-f]{32}", path.name) and is_active(path.name, base):
                raise ValueError("请先取消正在运行的批量任务，停止后再恢复数据")


@lru_cache(maxsize=32)
def _file_digest(path: str, size: int, modified: int) -> str:
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def current_backend() -> tuple[Callable[[str], dict[str, Any]], dict[str, Any]]:
    from .common import infer, model_status

    state = model_status()
    files: list[Path] = []
    if state["backend_loaded"] in ("neural", "hybrid_dep", "onnx"):
        model = Path(os.environ.get("MODEL_DIR", "outputs/best"))
        for name in (
            "model.pt",
            "model.onnx",
            "model.int8.onnx",
            "config.json",
            "run.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "special_tokens_map.json",
        ):
            if (model / name).exists():
                files.append(model / name)
    if state["backend_loaded"] in ("candidate", "hybrid_dep"):
        files.append(Path(os.environ.get("CANDIDATE_MODEL", "outputs/candidate_baseline.joblib")))
    if state.get("threshold_file"):
        files.append(Path(state["threshold_file"]))

    hashes = [(p.name, _file_digest(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)) for p in files]
    project = Path(__file__).resolve().parents[1]
    code_files = (
        "app/common.py",
        "src/model.py",
        "src/pipeline.py",
        "src/ner_fusion.py",
        "src/candidate_baseline.py",
        "src/dictionary_baseline.py",
    )
    code_hashes = [
        (name, _file_digest(str((project / name).resolve()), (project / name).stat().st_size, (project / name).stat().st_mtime_ns))
        for name in code_files
    ]
    runtime = {name: version(name) for name in ("torch", "transformers", "scikit-learn")}
    key = {"backend": state["backend_loaded"], "files": hashes, "inference_code": code_hashes, "runtime": runtime}
    return infer, {**state, "fingerprint": sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()}


def _csv(records: list[dict[str, Any]]) -> bytes:
    handle = io.StringIO(newline="")
    writer = csv.writer(handle)
    writer.writerow(
        ["row_index", "id", "original_text", "entity", "type", "label", "start", "end", "status", "error", "source_row_index"]
    )
    for row in records:
        for e in row["entities"] or [{}]:
            writer.writerow(
                [
                    csv_safe(x)
                    for x in (
                        row["row_index"],
                        row["id"],
                        row["text"],
                        e.get("text", ""),
                        e.get("type", ""),
                        LABELS.get(e.get("type", ""), ""),
                        e.get("start", ""),
                        e.get("end", ""),
                        row["status"],
                        row.get("error", ""),
                        row.get("source_row_index", ""),
                    )
                ]
            )
    return handle.getvalue().encode("utf-8-sig")


def snapshot(root: Path, metadata: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    with data_lock():
        metadata["updated_at"] = _now()
        payload = {"format": "cmeee-batch-v1", "metadata": dict(metadata), "records": records}
        atomic_bytes(root / "records.json", json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))
        atomic_bytes(root / "entities.csv", _csv(records))
        return {
            "metadata": dict(metadata),
            "records": list(records),
            "files": [str(root / "records.json"), str(root / "entities.csv")],
            "path": str(root / "records.json"),
        }


def validate_input(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 200:
        raise ValueError("任务输入须为 1–200 条")
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("row_index") != i or type(row.get("row_index")) is not int:
            raise ValueError("输入行号无效")
        if not isinstance(row.get("id"), str) or len(row["id"]) > 10000:
            raise ValueError("输入 ID 无效")
        if not isinstance(row.get("text"), str) or not row["text"].strip() or len(row["text"]) > 10000:
            raise ValueError("任务文本无效")
    return rows


@read_guarded
def read_job(job_id: str, root: str | Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    directory = _job_dir(job_id, root)
    payload = json.loads((directory / "records.json").read_text(encoding="utf-8"))
    if payload.get("format") != "cmeee-batch-v1":
        raise ValueError("任务格式无效")
    meta = payload["metadata"]
    records = payload["records"]
    if meta.get("job_id") != job_id or type(meta.get("total")) is not int or not 1 <= meta["total"] <= 200:
        raise ValueError("任务信息无效")
    if not isinstance(records, list) or len(records) > meta["total"] or meta.get("processed") != len(records):
        raise ValueError("任务进度无效")

    input_path = directory / "input.json"
    inputs = None
    if input_path.exists():
        input_bytes = input_path.read_bytes()
        if meta.get("input_sha256") and sha256(input_bytes).hexdigest() != meta["input_sha256"]:
            raise ValueError("任务输入快照校验失败（输入不一致）")
        saved_input = json.loads(input_bytes)
        if saved_input.get("format") != "cmeee-batch-input-v1":
            raise ValueError("任务输入格式无效")
        inputs = validate_input(saved_input["records"])
        if len(inputs) != meta["total"]:
            raise ValueError("输入条数与进度不一致")

    for i, row in enumerate(records):
        if (
            not isinstance(row, dict)
            or row.get("row_index") != i + 1
            or type(row.get("row_index")) is not int
            or not isinstance(row.get("id"), str)
            or not isinstance(row.get("text"), str)
            or len(row["text"]) > 10000
        ):
            raise ValueError("结果行无效")
        if row.get("status") not in ("ok", "empty", "error"):
            raise ValueError("结果状态无效")
        validate_entities(row["text"], row["entities"])
        if inputs and any(row.get(k) != inputs[i].get(k) for k in ("row_index", "id", "text")):
            raise ValueError("已完成结果与输入不一致")
    return payload, inputs


@read_guarded
def list_jobs(root: str | Path | None = None, limit: int = 100) -> list[dict[str, Any]]:
    base = batch_root(root)
    rows: list[dict[str, Any]] = []
    if not base.exists():
        return []
    for path in base.iterdir():
        if not path.is_dir() or not re.fullmatch(r"[0-9a-f]{32}", path.name):
            continue
        try:
            payload, inputs = read_job(path.name, base)
            meta = dict(payload["metadata"])
            active = is_active(path.name, base)
            status = meta.get("state") or ("completed" if meta.get("complete") else "interrupted")
            if status == "running" and not active:
                status = "interrupted"
            rows.append(
                {
                    **meta,
                    "state": status,
                    "active": active,
                    "can_resume": bool(inputs and not meta.get("complete") and not active),
                    "errors": sum(r["status"] == "error" for r in payload["records"]),
                }
            )
        except (OSError, ValueError, KeyError, TypeError):
            rows.append(
                {
                    "job_id": path.name,
                    "state": "damaged",
                    "updated_at": "",
                    "total": 0,
                    "processed": 0,
                    "can_resume": False,
                    "active": False,
                    "errors": 0,
                }
            )
    return sorted(rows, key=lambda x: x.get("updated_at", ""), reverse=True)[:limit]


def export_job(job_id: str, root: str | Path | None = None) -> dict[str, Any]:
    with data_lock():
        payload, _ = read_job(job_id, root)
        directory = _job_dir(job_id, root)
        atomic_bytes(directory / "entities.csv", _csv(payload["records"]))
        return {
            "metadata": payload["metadata"],
            "records": payload["records"],
            "files": [str(directory / "records.json"), str(directory / "entities.csv")],
            "path": str(directory / "records.json"),
        }


def _create(rows: list[dict[str, Any]], root: str | Path | None, backend: dict[str, Any], parent: str | None = None) -> str:
    validate_input(rows)
    with data_lock():
        directory = batch_root(root) / uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        meta = {
            "job_id": directory.name,
            "total": len(rows),
            "processed": 0,
            "complete": False,
            "cancelled": False,
            "model": backend or {},
            "offsets": "zero-based inclusive character offsets",
            "created_at": _now(),
            "state": "queued",
            "attempts": 0,
            "parent_job_id": parent,
        }
        input_bytes = json.dumps({"format": "cmeee-batch-input-v1", "records": rows}, ensure_ascii=False, indent=2).encode(
            "utf-8"
        )
        meta["input_sha256"] = sha256(input_bytes).hexdigest()
        atomic_bytes(directory / "input.json", input_bytes)
        snapshot(directory, meta, [])
        return directory.name


def _run(
    job_id: str,
    root: str | Path | None,
    infer_fn: Callable[[str], dict[str, Any]],
    backend: dict[str, Any],
    check_backend: bool = False,
) -> Iterator[dict[str, Any]]:
    lock = job_lock(job_id, root)
    with data_lock():
        try:
            lock.acquire(timeout=0)
        except Timeout:
            raise ValueError("任务正在运行，请勿重复启动") from None

    meta: dict[str, Any] | None = None
    records: list[dict[str, Any]] = []
    try:
        with data_lock():
            payload, inputs = read_job(job_id, root)
            meta = dict(payload["metadata"])
            records = list(payload["records"])
            if inputs is None:
                raise ValueError("旧任务没有完整输入快照，请用原文件新建任务")
            if meta["complete"]:
                raise ValueError("任务已经完成；可单独重跑失败项")
            if meta.get("model") != backend:
                raise ValueError("模型或阈值配置已变化，不能混用结果续跑；请新建任务")
            meta.update(state="running", cancelled=False, attempts=meta.get("attempts", 0) + 1)
            initial = snapshot(_job_dir(job_id, root), meta, records)
        yield initial

        for row in inputs[len(records) :]:
            if check_backend and current_backend()[1] != backend:
                raise ValueError("模型或阈值在任务期间变化，任务已暂停；请恢复原配置或新建任务")
            try:
                entities = validate_entities(row["text"], infer_fn(row["text"])["entities"])
                predicted = dict(row, entities=entities, status="ok" if entities else "empty", error="")
            except Exception as exc:
                predicted = dict(row, entities=[], status="error", error=str(exc))
            if check_backend and current_backend()[1] != backend:
                raise ValueError("模型或阈值在任务期间变化，任务已暂停；请恢复原配置或新建任务")
            records.append(predicted)
            meta["processed"] = len(records)
            meta["complete"] = len(records) == len(inputs)
            if meta["complete"]:
                meta["state"] = "completed_with_errors" if any(r["status"] == "error" for r in records) else "completed"
            yield snapshot(_job_dir(job_id, root), meta, records)
    except GeneratorExit:
        if meta is not None and not meta["complete"]:
            meta.update(cancelled=True, state="cancelled")
            snapshot(_job_dir(job_id, root), meta, records)
        raise
    except BaseException:
        if meta is not None and meta.get("state") == "running":
            meta["state"] = "interrupted"
            snapshot(_job_dir(job_id, root), meta, records)
        raise
    finally:
        lock.release()


def iter_batch(
    path: str | Path,
    infer_fn: Callable[[str], dict[str, Any]] | None = None,
    output_root: str | Path | None = None,
    backend: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    rows = read_batch(path)
    managed = infer_fn is None
    if infer_fn is None:
        infer_fn, backend = current_backend()
    backend = backend or {}
    job_id = _create(rows, output_root, backend)
    yield from _run(job_id, output_root, infer_fn, backend, managed)


def resume_job(
    job_id: str,
    infer_fn: Callable[[str], dict[str, Any]] | None = None,
    output_root: str | Path | None = None,
    backend: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    managed = infer_fn is None
    if infer_fn is None:
        infer_fn, backend = current_backend()
    yield from _run(job_id, output_root, infer_fn, backend or {}, managed)


def retry_failed(
    job_id: str,
    infer_fn: Callable[[str], dict[str, Any]] | None = None,
    output_root: str | Path | None = None,
    backend: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    managed = infer_fn is None
    with data_lock():
        if is_active(job_id, output_root):
            raise ValueError("请先停止原任务")
        payload, _ = read_job(job_id, output_root)
        failed = [r for r in payload["records"] if r["status"] == "error"]
        if not failed:
            raise ValueError("没有需要重跑的失败项")
        rows = [
            {
                "row_index": i,
                "id": r["id"],
                "text": r["text"],
                "source_row_index": r.get("source_row_index", r["row_index"]),
            }
            for i, r in enumerate(failed, 1)
        ]
    if infer_fn is None:
        infer_fn, backend = current_backend()
    backend = backend or {}
    new_id = _create(rows, output_root, backend, parent=job_id)
    yield from _run(new_id, output_root, infer_fn, backend, managed)
