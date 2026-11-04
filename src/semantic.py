"""Offline BGE CLS embeddings; model download is a separate explicit command."""
from functools import lru_cache
import json
import os
from pathlib import Path
from threading import Lock

import numpy as np

QUERY_PREFIX="为这个句子生成表示以用于检索相关文章："
ENCODER_LOCK=Lock()


@lru_cache(maxsize=2)
def encoder(model_dir):
    import torch
    from transformers import AutoModel,AutoTokenizer
    root=Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"语义模型不存在：{root}")
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    model=AutoModel.from_pretrained(root,local_files_only=True).eval().to("cpu")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    return tokenizer,model


@lru_cache(maxsize=512)
def _cached_vectors(model_dir,texts,query):
    import torch
    tokenizer,model=encoder(model_dir)
    vectors=[]
    with ENCODER_LOCK,torch.inference_mode():
        for start in range(0,len(texts),16):
            batch=list(texts[start:start+16])
            if query:
                batch=[QUERY_PREFIX+t for t in batch]
            inputs=tokenizer(batch,padding=True,truncation=True,max_length=512,return_tensors="pt")
            result=model(**inputs).last_hidden_state[:,0]
            vectors.append(torch.nn.functional.normalize(result,p=2,dim=1).cpu().numpy())
    return np.concatenate(vectors).astype(np.float32)


def embed(texts,model_dir,query=False):
    if not texts:
        return np.empty((0,512),dtype=np.float32)
    return _cached_vectors(str(Path(model_dir).resolve()),tuple(texts),bool(query)).copy()


def metadata(model_dir):
    root=Path(model_dir)
    data=json.loads((root/"provenance.json").read_text(encoding="utf-8"))
    return {**data,"directory":str(root),"pooling":"CLS L2 normalized","query_prefix":QUERY_PREFIX}


def retrieval_state(index):
    requested=os.environ.get("RAG_RETRIEVAL","auto")
    if requested not in ("auto","lexical","hybrid"):
        raise ValueError("RAG_RETRIEVAL 必须为 auto、lexical 或 hybrid")
    model_dir=os.environ.get("RAG_EMBEDDING_DIR",index.get("semantic",{}).get("directory","models/bge-small-zh-v1.5"))
    available="dense_matrix" in index and Path(model_dir,"config.json").exists()
    if available and metadata(model_dir).get("revision")!=index["semantic"].get("revision"):
        raise ValueError("语义模型版本与索引不一致，请重新建立索引")
    if requested=="hybrid" and not available:
        raise FileNotFoundError("混合检索需要本地语义模型和带向量的索引，请运行 python -m src.rag_index")
    return {"requested":requested,"used":"hybrid" if available and requested!="lexical" else "lexical",
            "model_dir":model_dir,"revision":index.get("semantic",{}).get("revision","")}
