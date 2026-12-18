"""Local diagnostics; this entry point runs even when project dependencies are absent."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import warnings
from contextlib import closing
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREFIX = "CME_DIAGNOSTIC_JSON="
DEPENDENCIES = (
    ("torch", (2, 1), (3,)),
    ("transformers", (4, 49), (6,)),
    ("gradio", (5, 25), (6,)),
    ("huggingface-hub", (0, 28), (2,)),
    ("fastapi", (0, 115), (1,)),
    ("uvicorn", (0, 30), (1,)),
    ("httpx", (0, 27), (1,)),
    ("scikit-learn", (1, 5), (2,)),
    ("filelock", (3, 13), (5,)),
)
OPTIONAL_PACKAGES = (
    ("onnxruntime", "ONNX Runtime INT8 推理加速"),
    ("jieba", "中文医学分词与 BM25 检索"),
    ("rank-bm25", "BM25 词面排序"),
    ("PyMuPDF", "PDF 临床指南解析"),
    ("python-docx", "Word (.docx) 临床资料解析"),
    ("safetensors", "安全权重加载"),
)
PATH_SETTINGS = {
    "CANDIDATE_MODEL": "outputs/candidate_baseline.joblib",
    "MODEL_DIR": "outputs/best",
    "RAG_EMBEDDING_DIR": "models/bge-small-zh-v1.5",
    "RAG_RERANKER_DIR": "models/bge-reranker-v2-m3",
    "RAG_INDEX": "outputs/rag_index.joblib",
    "KNOWLEDGE_DIR": "knowledge",
    "CHAT_HISTORY_DB": "outputs/chat_history.sqlite3",
    "REVIEW_DB": "outputs/review.sqlite3",
    "BATCH_DIR": "outputs/batches",
    "BACKUP_DIR": "outputs/backups",
    "USER_DATA_LOCK": "outputs/.user_data.lock",
}
STATES = {"ok": "通过", "warning": "提醒", "error": "需处理", "info": "说明"}
VALID_BACKENDS = ("auto", "neural", "candidate", "hybrid_dep", "onnx", "gliner")


def _version_ok(value: str, minimum: tuple[int, ...], maximum: tuple[int, ...]) -> bool | None:
    # Project requirements use numeric release bounds only.
    try:
        from packaging.version import Version

        v = Version(value)
        return Version(".".join(map(str, minimum))) <= v < Version(".".join(map(str, maximum)))
    except ImportError:
        match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:\+[^\s]+)?", value)
        if not match:
            return None
        release = tuple(map(int, match.group(1).split(".")))
        size = max(len(release), len(minimum), len(maximum))
        def pad(x: tuple[int, ...]) -> tuple[int, ...]:
            return x + (0,) * (size - len(x))
        return pad(minimum) <= pad(release) < pad(maximum)


def _path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return (root / path if not path.is_absolute() else path).resolve()


def _read_json(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("JSON 顶层必须是对象")
    return data


def _worker_request(kind: str, root: Path, env: dict[str, str], timeout: int = 45) -> dict:
    child_env = dict(env)
    child_env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "GRADIO_ANALYTICS_ENABLED": "False",
            "PYTHONPATH": str(PROJECT_ROOT),
            "PYTHONIOENCODING": "utf-8",
        }
    )
    try:
        result = subprocess.run(
            [sys.executable, "-m", "src.diagnostics", "--worker", kind],
            cwd=root,
            env=child_env,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"检查超过 {timeout} 秒仍未完成；可先检查模型路径和本机资源后重试", "timeout": True}
    except OSError as exc:
        return {"ok": False, "error": f"无法启动检查进程：{exc}"}
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(PREFIX):
            try:
                return json.loads(line[len(PREFIX) :])
            except ValueError:
                break
    return {"ok": False, "error": ("检查进程未返回结果。" + result.stderr[-1200:]).strip()}


def _writable(path: Path) -> None:
    parent = Path(path)
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        raise ValueError(f"父路径不是目录：{parent}")
    with tempfile.TemporaryFile(prefix="cmeee_check_", dir=parent) as handle:
        handle.write(b"check")
        handle.flush()


def collect(
    root: str | Path | None = None,
    env: dict[str, str] | None = None,
    probe: bool = False,
    port: int | str | None = None,
    check_index: bool = True,
) -> dict:
    root = Path(root or PROJECT_ROOT).resolve()
    env = dict(os.environ if env is None else env)
    checks: list[dict] = []

    def add(code: str, title: str, status: str, detail: object, action: str = "") -> None:
        checks.append(
            {
                "id": code,
                "title": title,
                "status": status,
                "detail": str(detail)[:1800],
                "action": action,
            }
        )

    paths = {key: _path(root, env.get(key) or default) for key, default in PATH_SETTINGS.items()}
    effective = {**env, **{k: str(v) for k, v in paths.items() if k != "RAG_EMBEDDING_DIR" or k in env}}
    backend = env.get("MODEL_BACKEND", "auto")
    retrieval = env.get("RAG_RETRIEVAL", "auto")

    add(
        "python",
        "Python 环境",
        "ok" if sys.version_info >= (3, 10) else "error",
        f"{platform.python_version()} · {sys.executable}",
        "Python 至少需要 3.10；建议使用已验证的 3.11/3.12/3.13 环境。" if sys.version_info < (3, 10) else "",
    )

    dependencies_ok = True
    for name, minimum, maximum in DEPENDENCIES:
        bounds = f">={'.'.join(map(str, minimum))},<{'.'.join(map(str, maximum))}"
        try:
            value = metadata.version(name)
            valid = _version_ok(value, minimum, maximum)
            status = "ok" if valid else "warning" if valid is None else "error"
            detail = f"已安装 {value}；项目要求 {bounds}"
        except metadata.PackageNotFoundError:
            status = "error"
            detail = f"当前 Python 未安装；项目要求 {bounds}"
        except (ValueError, OSError) as exc:
            status = "error"
            detail = f"无法读取安装信息：{exc}"
        if status == "error":
            dependencies_ok = False
        add(
            "dependency:" + name,
            name,
            status,
            detail,
            "在上方 Python 对应的环境运行：python -m pip install -r requirements.txt" if status != "ok" else "",
        )

    for pkg, desc in OPTIONAL_PACKAGES:
        try:
            val = metadata.version(pkg)
            add("capability:" + pkg, f"{pkg} ({desc})", "ok", f"已安装 {val}")
        except (metadata.PackageNotFoundError, KeyError):
            add("capability:" + pkg, f"{pkg} ({desc})", "info", "未安装（可选增强功能将自动降级）")

    add(
        "backend",
        "实体模型模式",
        "ok" if backend in VALID_BACKENDS else "error",
        backend,
        f"MODEL_BACKEND 请选择 {', '.join(VALID_BACKENDS)}。" if backend not in VALID_BACKENDS else "",
    )

    if backend == "auto":
        if (paths["MODEL_DIR"] / "model.int8.onnx").is_file() or (paths["MODEL_DIR"] / "model.onnx").is_file():
            selected = "onnx"
        elif paths["CANDIDATE_MODEL"].is_file():
            selected = "candidate"
        else:
            selected = "neural"
    else:
        selected = backend

    add(
        "selected_model",
        "当前实体模型",
        "info",
        f"{selected} · {paths['CANDIDATE_MODEL'] if selected == 'candidate' else paths['MODEL_DIR']}",
    )

    def file_check(code: str, title: str, path: Path, action: str, required: bool = True) -> bool:
        try:
            valid = path.is_file() and path.stat().st_size > 0
        except OSError:
            valid = False
        add(
            code,
            title,
            "ok" if valid else "error" if required else "warning",
            str(path) if valid else f"文件不存在、为空或不可读：{path}",
            action if not valid else "",
        )
        return valid

    neural_ok = True
    if selected in ("neural", "hybrid_dep", "onnx"):
        model = paths["MODEL_DIR"]
        action = "解压原 CMeEE 神经模型包；将 MODEL_DIR 或启动参数 -ModelDir 指向包含 model.pt / model.onnx 的 best 目录。"
        if selected == "onnx":
            onnx_file = (
                model / "model.int8.onnx"
                if (model / "model.int8.onnx").is_file()
                else model / "model.onnx"
            )
            neural_ok = file_check("neural_weights", "ONNX 神经模型权重", onnx_file, action)
        else:
            neural_ok = file_check("neural_weights", "神经模型权重", model / "model.pt", action)
        try:
            config = _read_json(model / "config.json")
            if not isinstance(config.get("model_type"), str):
                raise ValueError("缺少 model_type")
            add("neural_config", "神经模型配置", "ok", model / "config.json")
        except (OSError, ValueError, TypeError) as exc:
            neural_ok = False
            add("neural_config", "神经模型配置", "error", exc, action)
        tokenizer = next(
            (model / n for n in ("tokenizer.json", "vocab.txt") if (model / n).is_file() and (model / n).stat().st_size),
            None,
        )
        if tokenizer:
            add("neural_tokenizer", "神经模型分词文件", "ok", tokenizer)
        else:
            neural_ok = False
            add("neural_tokenizer", "神经模型分词文件", "error", "缺少 tokenizer.json 或 vocab.txt", action)

    candidate_ok = True
    if selected in ("candidate", "hybrid_dep"):
        candidate_ok = file_check(
            "candidate_weights",
            "候选分类模型",
            paths["CANDIDATE_MODEL"],
            "恢复源码包中的 outputs/candidate_baseline.joblib，或把 CANDIDATE_MODEL 指向原文件。",
        )

    threshold = env.get("NER_THRESHOLDS")
    if threshold:
        if selected == "candidate":
            add(
                "thresholds",
                "分类阈值",
                "warning",
                "候选模式不会使用 NER_THRESHOLDS。",
                "需要原神经模型阈值实验时，改用 neural；普通运行可清除 NER_THRESHOLDS。",
            )
        else:
            try:
                data = _read_json(_path(root, threshold))
                values = data.get("thresholds")
                types = {"dis", "sym", "dru", "equ", "pro", "bod", "ite", "mic", "dep"}
                if data.get("units") != "logit" or not isinstance(values, dict) or set(values) - types:
                    raise ValueError("须为九类 logit thresholds 字典")
                if any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in values.values()):
                    raise ValueError("阈值必须是有限数字")
                add("thresholds", "分类阈值", "ok", _path(root, threshold))
            except (OSError, ValueError, TypeError) as exc:
                add("thresholds", "分类阈值", "error", exc, "清除 NER_THRESHOLDS 使用默认阈值，或选用完整的项目实验配置。")

    if retrieval not in ("auto", "lexical", "hybrid"):
        add("retrieval", "检索模式", "error", retrieval, "RAG_RETRIEVAL 请选择 auto、lexical 或 hybrid。")
    else:
        add("retrieval", "检索模式", "ok", retrieval)

    index_result = None
    if not check_index:
        add("knowledge_index", "知识索引", "info", "本次跳过索引内容检查，适用于重建索引之前。")
    elif not paths["RAG_INDEX"].is_file():
        add(
            "knowledge_index",
            "知识索引",
            "error",
            f"索引不存在：{paths['RAG_INDEX']}",
            "在知识库管理页重新建立索引，或用当前 Python 运行 python -m src.rag_index。",
        )
    elif dependencies_ok:
        index_result = _worker_request("index", root, effective)
        add(
            "knowledge_index",
            "知识索引",
            "ok" if index_result.get("ok") else "error",
            (
                f"{index_result['documents']} 份资料，{index_result['passages']} 个片段；实际检索 {index_result['retrieval']}"
                if index_result.get("ok")
                else index_result.get("error", "检查失败")
            ),
            "" if index_result.get("ok") else "确认资料清单和本地语义模型完整，再在知识库管理页重新建立索引。",
        )
    else:
        add("knowledge_index", "知识索引", "info", "先安装或修复项目依赖，之后重试内容与版本校验。")

    needs_semantic = retrieval == "hybrid" or bool(index_result and index_result.get("retrieval") == "hybrid")
    semantic_path = (
        paths["RAG_EMBEDDING_DIR"]
        if "RAG_EMBEDDING_DIR" in env
        else _path(root, (index_result or {}).get("model_dir", str(paths["RAG_EMBEDDING_DIR"])))
    )
    if needs_semantic:
        model_dir = semantic_path
        required_base = ("config.json", "model.safetensors", "tokenizer_config.json")
        missing = [n for n in required_base if not (model_dir / n).is_file() or (model_dir / n).stat().st_size == 0]
        if not any((model_dir / n).is_file() for n in ("tokenizer.json", "vocab.txt")):
            missing.append("tokenizer.json/vocab.txt")
        add(
            "semantic_files",
            "离线语义模型",
            "error" if missing else "ok",
            f"{model_dir}；缺少：{', '.join(missing)}" if missing else model_dir,
            (
                "重新解压源码包中的 models/bge-small-zh-v1.5，或修正 RAG_EMBEDDING_DIR；需要纯词面检索时显式设置 RAG_RETRIEVAL=lexical。"
                if missing
                else ""
            ),
        )
    else:
        detail = (
            "实际检索为纯词面，本次无需加载语义编码模型。"
            if index_result and index_result.get("ok")
            else "实际检索尚未确认；请先处理依赖或索引检查项。"
        )
        add("semantic_files", "离线语义模型", "info", detail)

    for key in ("CHAT_HISTORY_DB", "REVIEW_DB", "RAG_INDEX", "BATCH_DIR", "BACKUP_DIR", "USER_DATA_LOCK"):
        target = paths[key]
        directory = target if key in ("BATCH_DIR", "BACKUP_DIR") else target.parent
        try:
            _writable(directory)
            add("storage:" + key, "写入位置 " + key, "ok", directory)
        except (OSError, ValueError) as exc:
            add(
                "storage:" + key,
                "写入位置 " + key,
                "error",
                exc,
                "将项目和用户数据放到可写目录，或修正对应路径；保留已有数据。",
            )

    for key in ("CHAT_HISTORY_DB", "REVIEW_DB"):
        path = paths[key]
        if not path.exists():
            add("database:" + key, "数据文件 " + key, "info", "首次使用时创建。")
            continue
        try:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
                result = db.execute("PRAGMA quick_check").fetchone()[0]
                if result != "ok":
                    raise ValueError(result)
                names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                expected = {"conversations", "turns"} if key == "CHAT_HISTORY_DB" else {"review_tasks"}
                if names and not expected <= names:
                    raise ValueError("数据库结构不属于当前功能；请核对数据路径")
            if not os.access(path, os.W_OK) or not (path.stat().st_mode & 0o222):
                raise PermissionError("数据库文件为只读")
            add("database:" + key, "数据文件 " + key, "ok", "SQLite 快速完整性检查通过。")
        except (OSError, ValueError, sqlite3.Error) as exc:
            add(
                "database:" + key,
                "数据文件 " + key,
                "error",
                exc,
                "先保留当前数据文件；使用“备份与恢复”页中已校验的正常备份恢复。",
            )

    check_port = port if port is not None else env.get("GRADIO_SERVER_PORT")
    if check_port is not None:
        try:
            if isinstance(check_port, bool):
                raise ValueError("端口须为 1–65535 的整数")
            number = int(check_port)
            if str(number) != str(check_port) or not 1 <= number <= 65535:
                raise ValueError("端口须为 1–65535 的整数")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", number))
            add("port", "本机页面端口", "ok", number)
        except (OSError, ValueError, TypeError) as exc:
            add(
                "port",
                "本机页面端口",
                "warning",
                exc,
                "若页面已经运行，此提示属正常；启动新实例时可停止原服务或设置其他 GRADIO_SERVER_PORT。",
            )

    if probe:
        ready = dependencies_ok and neural_ok and candidate_ok and backend in VALID_BACKENDS
        if ready:
            actual = _worker_request("model", root, effective)
            add(
                "model_load",
                "实际模型加载与样例推理",
                "ok" if actual.get("ok") else "error",
                (
                    f"{actual['backend']} · {actual['device']}；自编样例返回 {actual['entities']} 个实体"
                    if actual.get("ok")
                    else actual.get("error", "检查失败")
                ),
                "" if actual.get("ok") else "核对模型文件及当前 Python 环境；依赖二进制或模型版本变化后重启服务。",
            )
            if actual.get("warnings"):
                add(
                    "model_warnings",
                    "模型运行库版本提醒",
                    "warning",
                    "\n".join(actual["warnings"])[:1800],
                    "模型和运行库版本不同可能影响结果；对照原模型环境后再选择固定版本，修复后重启。",
                )
        else:
            add("model_load", "实际模型加载与样例推理", "info", "请先处理模型文件或依赖问题。")
        if needs_semantic and not any(c["id"] == "semantic_files" and c["status"] == "error" for c in checks):
            actual = _worker_request("semantic", root, {**effective, "RAG_EMBEDDING_DIR": str(semantic_path)})
            add(
                "semantic_load",
                "实际语义模型加载",
                "ok" if actual.get("ok") else "error",
                f"本地编码成功，维度 {actual['dimension']}" if actual.get("ok") else actual.get("error", "检查失败"),
                "" if actual.get("ok") else "核对本地语义模型文件和 transformers / torch 安装，修复后重新建立索引。",
            )
    else:
        add(
            "runtime_probe",
            "实际模型加载",
            "info",
            "本次为基础检查；文件存在不代表模型已成功加载。",
            "命令行加 --probe，可实际加载实体模型和启用的语义模型并运行自编样例。",
        )

    counts = {k: sum(c["status"] == k for c in checks) for k in STATES}
    critical = {
        "python",
        "backend",
        "neural_weights",
        "neural_config",
        "neural_tokenizer",
        "candidate_weights",
        "thresholds",
        "model_load",
    }
    startup_ready = not any(
        c["status"] == "error" and (c["id"] in critical or c["id"].startswith("dependency:")) for c in checks
    )
    return {
        "format": "cmeee-environment-v1",
        "checked_at": datetime.now(UTC).isoformat(),
        "interpreter": {
            "path": sys.executable,
            "version": platform.python_version(),
            "platform": platform.platform(),
            "virtual_environment": sys.prefix != sys.base_prefix,
        },
        "settings": {
            "project": str(root),
            "requested_backend": backend,
            "selected_backend": selected,
            "retrieval": retrieval,
        },
        "probe": bool(probe),
        "checks": checks,
        "counts": counts,
        "ready": counts["error"] == 0,
        "startup_ready": startup_ready,
    }


def _worker(kind: str) -> dict:
    try:
        if kind == "index":
            from .rag import load_index
            from .semantic import retrieval_state

            index = load_index(os.environ["RAG_INDEX"], os.environ["KNOWLEDGE_DIR"])
            state = retrieval_state(index)
            data = {
                "documents": len(index["documents"]),
                "passages": len(index["passages"]),
                "retrieval": state["used"],
                "model_dir": state["model_dir"],
            }
        elif kind == "model":
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter("always")
                from app.common import infer, model_status

                state = model_status()
                result = infer("腹痛就诊内科。")
            data = {
                "backend": state["backend_loaded"],
                "device": state["device"],
                "entities": len(result["entities"]),
                "warnings": list(dict.fromkeys(str(w.message) for w in notices))[:5],
            }
        elif kind == "semantic":
            from .semantic import embed

            vectors = embed(["项目说明"], os.environ["RAG_EMBEDDING_DIR"], query=True)
            data = {"dimension": int(vectors.shape[1])}
        else:
            raise ValueError("未知检查")
        return {"ok": True, **data}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1800]}


def save_report(report: dict, path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(name, target)
    finally:
        Path(name).unlink(missing_ok=True)
    return str(target.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 Python、依赖、模型、索引与用户数据位置。")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-index", action="store_true", help="重建索引前跳过索引内容检查")
    parser.add_argument("--startup", action="store_true", help="仅把依赖和实体模型错误作为启动阻塞；其余错误仍写入报告")
    parser.add_argument("--worker", choices=["index", "model", "semantic"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(PREFIX + json.dumps(_worker(args.worker), ensure_ascii=False))
        return 0
    report = collect(args.root, probe=args.probe, port=args.port, check_index=not args.skip_index)
    print(f"Python: {report['interpreter']['path']}")
    for row in report["checks"]:
        print(f"[{STATES[row['status']]}] {row['title']}：{row['detail']}")
        if row["action"]:
            print("  建议：" + row["action"])
    if args.output:
        print("诊断报告：" + save_report(report, args.output))
    print(f"检查结束：{report['counts']['error']} 项需处理，{report['counts']['warning']} 项提醒。")
    return 0 if (report["startup_ready"] if args.startup else report["ready"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
