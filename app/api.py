"""FastAPI service: backward-compatible v0 endpoints + versioned /api/v1 + SSE streaming."""
from __future__ import annotations

import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.rag import load_index

from .common import infer, infer_detailed, model_status
from .history import delete_conversation, get_conversation, list_conversations
from .knowledge import KnowledgeManager
from .rag_service import ask, ask_stream
from .review_service import ReviewStore
from .schemas import ActiveLearningExportRequest, PredictRequest, RAGQueryRequest, ReviewSaveRequest

app = FastAPI(title="中文医学文本实体识别与本地混合 RAG 系统", version="2.0.0")


# Keep legacy v0 request schemas intact for existing tests & clients
class Request(BaseModel):
    text: str


class RAGRequest(BaseModel):
    question: str
    top_k: int = 3
    mode: str = "extractive"
    history: list[dict[str, str]] = []


@app.get("/health")
@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    try:
        return {"status": "ready", **model_status()}
    except Exception as exc:
        return {
            "status": "model_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
            "hint": "使用当前 Python 运行 python -m src.diagnostics --probe 查看模型与依赖检查。",
        }


@app.post("/predict")
def predict(request: Request) -> dict[str, Any]:
    try:
        return infer(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=f"模型未就绪: {exc}") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"模型暂不可用：{type(exc).__name__}: {exc}；请运行环境检查后重试。",
        ) from exc


@app.post("/api/v1/ner/predict")
def predict_v1(request: PredictRequest) -> dict[str, Any]:
    try:
        return infer_detailed(
            request.text,
            labels=request.labels,
            include_scores=request.include_scores,
            include_ontology=request.include_ontology,
            redact_phi=request.scrub_phi,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=f"模型未就绪: {exc}") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"模型暂不可用：{type(exc).__name__}: {exc}",
        ) from exc


@app.get("/rag/health")
@app.get("/api/v1/rag/health")
def rag_health() -> dict[str, Any]:
    try:
        index = load_index(
            os.environ.get("RAG_INDEX", "outputs/rag_index.joblib"),
            os.environ.get("KNOWLEDGE_DIR", "knowledge"),
        )
        return {
            "status": "ready",
            "documents": len(index["documents"]),
            "passages": len(index["passages"]),
            "schema_version": index.get("schema_version", 2),
        }
    except Exception as exc:
        return {
            "status": "index_unavailable",
            "detail": f"{type(exc).__name__}: {exc}",
            "hint": "在知识库管理页检查资料并重新建立索引，或运行 python -m src.diagnostics。",
        }


@app.post("/rag/query")
def rag_query(request: RAGRequest) -> dict[str, Any]:
    try:
        return ask(request.question, request.top_k, request.mode, history=request.history[-12:])
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"问答资料暂不可用：{type(exc).__name__}: {exc}；请检查环境和知识索引后重试。",
        ) from exc


@app.post("/api/v1/rag/query")
def rag_query_v1(request: RAGQueryRequest) -> dict[str, Any]:
    try:
        return ask(request.question, request.top_k, request.mode, history=request.history[-12:])
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"问答资料暂不可用：{type(exc).__name__}: {exc}") from exc


@app.post("/api/v1/rag/stream")
def rag_stream_v1(request: RAGQueryRequest) -> StreamingResponse:
    def event_stream():
        try:
            for event in ask_stream(
                request.question,
                request.top_k,
                request.mode,
                history=request.history[-12:],
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err = {"type": "error", "detail": f"{type(exc).__name__}: {exc}"}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/v1/knowledge")
def knowledge_list() -> dict[str, Any]:
    try:
        return {"documents": KnowledgeManager().catalog()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/v1/knowledge/rebuild")
def knowledge_rebuild() -> dict[str, Any]:
    try:
        res = KnowledgeManager().rebuild()
        return {"documents": len(res["documents"]), "passages": len(res["passages"])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/api/v1/knowledge/{doc_id}")
def knowledge_delete(doc_id: str) -> dict[str, Any]:
    try:
        KnowledgeManager().remove(doc_id)
        return {"removed": doc_id}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/history")
def history_list(search: str = "", limit: int = 20, offset: int = 0, favorites_only: bool = False) -> dict[str, Any]:
    return {"conversations": list_conversations(search=search, limit=limit, offset=offset, favorites_only=favorites_only)}


@app.get("/api/v1/history/{conversation_id}")
def history_get(conversation_id: str) -> dict[str, Any]:
    rec = get_conversation(conversation_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return rec


@app.delete("/api/v1/history/{conversation_id}")
def history_delete(conversation_id: str) -> dict[str, Any]:
    if not delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"deleted": conversation_id}


@app.get("/api/v1/review/summary")
def review_summary() -> dict[str, Any]:
    return ReviewStore().summary()


@app.get("/api/v1/review/tasks")
def review_tasks(status: str = "all", error_code: str = "all", kind: str = "all", limit: int = 100) -> dict[str, Any]:
    try:
        return {"tasks": ReviewStore().list(status=status, error_code=error_code, kind=kind, limit=limit)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/review/tasks/{task_id}/save")
def review_save(task_id: str, request: ReviewSaveRequest) -> dict[str, Any]:
    try:
        return ReviewStore().save(
            task_id,
            request.proposal,
            note=request.note,
            expected_revision=request.expected_revision,
            mark_reviewed=request.mark_reviewed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/review/export-training")
def review_export_training(request: ActiveLearningExportRequest) -> dict[str, Any]:
    from src.active_learning import export_reviewed_to_cmeee

    try:
        return export_reviewed_to_cmeee(output_path=request.output_path, forbidden_paths=request.exclude_paths)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/batches")
def batch_list(limit: int = 100) -> dict[str, Any]:
    from .batch_service import list_jobs

    return {"jobs": list_jobs(limit=limit)}


@app.get("/api/v1/batches/{job_id}")
def batch_get(job_id: str) -> dict[str, Any]:
    from .batch_service import read_job

    try:
        payload, _ = read_job(job_id)
        return payload
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/diagnostics")
def api_diagnostics(probe: bool = False) -> dict[str, Any]:
    from src.diagnostics import collect

    return collect(probe=probe)
