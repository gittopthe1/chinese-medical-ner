"""Build an auditable local TF-IDF index from an explicit document manifest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import os
import tempfile
from .knowledge_state import knowledge_lock
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer


def chunks(text, size=450, overlap=80):
    if size <= overlap or overlap < 0:
        raise ValueError("chunk_size 必须大于 overlap")
    text = text.strip()
    if not text:
        return
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            breaks=[m.end() for m in re.finditer(r"\n\n|[。！？]",text[start:end])]
            usable=[b for b in breaks if b>=size//2]
            if usable:
                end=start+usable[-1]
        yield start, text[start:end]
        if end == len(text):
            break
        # Start the overlap at a full sentence/paragraph whenever possible.
        next_start=max(start+1,end-overlap)
        boundary=re.search(r"\n\n|[。！？]",text[next_start:end])
        start=next_start+boundary.end() if boundary else end


def read_sources(source_dir):
    root = Path(source_dir).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("documents")
    if not isinstance(entries, list):
        raise ValueError("manifest.json 的 documents 必须是数组")
    overlay_path=root/'user_manifest.json'
    overlay=json.loads(overlay_path.read_text(encoding='utf-8')) if overlay_path.exists() else {}
    uploads=overlay.get('documents',[]);disabled=overlay.get('disabled_builtin_ids',[])
    if not isinstance(uploads,list) or not isinstance(disabled,list) or any(not isinstance(x,str) for x in disabled):
        raise ValueError('用户清单格式无效')
    entries=[dict(e,origin='builtin') for e in entries if e.get('id') not in disabled]+[dict(e,origin='uploaded') for e in uploads]
    seen = set()
    records = []
    for entry in entries:
        doc_id = entry.get("id")
        relative = entry.get("file")
        if not isinstance(doc_id, str) or not doc_id or doc_id in seen:
            raise ValueError(f"无效或重复的文档 id: {doc_id}")
        seen.add(doc_id)
        if not isinstance(relative, str):
            raise ValueError("file 必须是相对路径")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in (".txt", ".md"):
            raise ValueError(f"只允许知识库内的 .txt 或 .md 文档: {relative}")
        if path.stat().st_size > 2_000_000:
            raise ValueError(f"文档超过 2 MB: {relative}")
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            raise ValueError(f"文档为空: {relative}")
        if not isinstance(entry.get("title"), str) or not entry["title"].strip():
            raise ValueError(f"缺少文档标题: {relative}")
        records.append({
            "id": doc_id,
            "origin": entry["origin"],
            "file": relative,
            "title": entry["title"],
            "source_url": entry.get("source_url") or "",
            "version": str(entry.get("version") or ""),
            "updated_at": str(entry.get("updated_at") or ""),
            "sha256": sha256(content.encode("utf-8")).hexdigest(),
            "content": content,
        })
    return records


def build_index(source_dir, output, chunk_size=450, overlap=80,semantic_model=None):
    with knowledge_lock(str(Path(output).resolve())):
        return _build_index(source_dir,output,chunk_size,overlap,semantic_model)


def _build_index(source_dir,output,chunk_size,overlap,semantic_model):
    docs = read_sources(source_dir)
    passages = []
    for doc in docs:
        for n, (start, passage) in enumerate(chunks(doc["content"], chunk_size, overlap)):
            passages.append({
                "id": f"{doc['id']}:{n}",
                "document_id": doc["id"],
                "title": doc["title"],
                "file": doc["file"],
                "source_url": doc["source_url"],
                "version": doc["version"],
                "updated_at": doc["updated_at"],
                "char_start": start,
                "text": passage,
            })
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
                                 sublinear_tf=True, lowercase=True)
    search_texts=[p["title"]+"\n"+p["text"] for p in passages]
    if search_texts:
        matrix = vectorizer.fit_transform(search_texts)
    else:
        from scipy.sparse import csr_matrix
        vectorizer=None
        matrix=csr_matrix((0,0))
    artifact = {
        "documents": [{k: v for k, v in doc.items() if k != "content"} for doc in docs],
        "passages": passages,
        "vectorizer": vectorizer,
        "matrix": matrix,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "schema_version":2,
    }
    if semantic_model and search_texts:
        from .semantic import embed,metadata
        artifact["dense_matrix"]=embed(search_texts,semantic_model)
        artifact["semantic"]=metadata(semantic_model)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix=target.name+'.',suffix='.tmp',dir=target.parent)
    os.close(fd)
    try:
        joblib.dump(artifact, temporary, compress=3)
        os.replace(temporary,target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return artifact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default="knowledge")
    parser.add_argument("--output", default="outputs/rag_index.joblib")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=80)
    parser.add_argument("--semantic-model",default="models/bge-small-zh-v1.5")
    parser.add_argument("--lexical-only",action="store_true")
    args = parser.parse_args()
    semantic=None if args.lexical_only or not Path(args.semantic_model,"config.json").exists() else args.semantic_model
    result = build_index(args.source_dir, args.output, args.chunk_size, args.overlap,semantic_model=semantic)
    print(f"已索引 {len(result['documents'])} 份文档、{len(result['passages'])} 个片段：{args.output}")


if __name__ == "__main__":
    main()
