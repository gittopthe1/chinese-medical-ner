from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .common import infer, model_status
from .rag_service import ask
from src.rag import load_index
import os

app = FastAPI(title="中文医学文本实体识别", version="0.1.0")


class Request(BaseModel):
    text: str


class RAGRequest(BaseModel):
    question: str
    top_k: int = 3
    mode: str = "extractive"
    history: list[dict[str,str]] = []


@app.get("/health")
def health():
    try:
        return {"status": "ready", **model_status()}
    except Exception as exc:
        return {"status": "model_unavailable", "detail": f"{type(exc).__name__}: {exc}",
                "hint": "使用当前 Python 运行 python -m src.diagnostics --probe 查看模型与依赖检查。"}


@app.post("/predict")
def predict(request: Request):
    try:
        return infer(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=f"模型未就绪: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"模型暂不可用：{type(exc).__name__}: {exc}；请运行环境检查后重试。") from exc


@app.get("/rag/health")
def rag_health():
    try:
        index = load_index(os.environ.get("RAG_INDEX", "outputs/rag_index.joblib"),
                           os.environ.get("KNOWLEDGE_DIR", "knowledge"))
        return {"status": "ready", "documents": len(index["documents"]),
                "passages": len(index["passages"])}
    except Exception as exc:
        return {"status": "index_unavailable", "detail": f"{type(exc).__name__}: {exc}",
                "hint": "在知识库管理页检查资料并重新建立索引，或运行 python -m src.diagnostics。"}


@app.post("/rag/query")
def rag_query(request: RAGRequest):
    try:
        return ask(request.question, request.top_k, request.mode,history=request.history[-12:])
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"问答资料暂不可用：{type(exc).__name__}: {exc}；请检查环境和知识索引后重试。") from exc

