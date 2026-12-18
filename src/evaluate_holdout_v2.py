"""Replay known questions; verify reconstructed set hash and source-grounded wording."""
import argparse
import json
import sys
import time
from hashlib import sha256
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--project-root",default=".")
    parser.add_argument("--questions",default="evaluation/replay_v3.json")
    parser.add_argument("--freeze",default="evaluation/replay_v3_provenance.json")
    parser.add_argument("--output",default="reports/rag_replay_v3.json")
    args=parser.parse_args()
    questions=Path(args.questions).resolve();freeze=json.loads(Path(args.freeze).read_text(encoding="utf-8"))
    if sha256(questions.read_bytes()).hexdigest()!=freeze["sha256"]:
        raise ValueError("留出题集已变化，不能沿用原冻结说明")
    root=Path(args.project_root).resolve();sys.path.insert(0,str(root))
    # A -m invocation has already imported src from the caller's checkout.
    # Drop it before selecting an explicitly requested comparison checkout.
    for module_name in list(sys.modules):
        if module_name == 'src' or module_name.startswith('src.'):
            sys.modules.pop(module_name,None)
    from src.rag import answer, load_index, retrieve
    try:
        from src.rag import answer_with_context
    except ImportError:
        answer_with_context=None
    from src.rag_index import read_sources
    try:
        from src.response_style import grounded_answer
    except ImportError:
        grounded_answer=None
    import os
    os.chdir(root)
    index=load_index()
    docs={d["id"]:d["content"] for d in read_sources("knowledge")}
    rows=[];started=time.monotonic()
    for item in json.loads(questions.read_text(encoding="utf-8")):
        q=item["question"]
        result=(answer_with_context(q,index,history=item.get("history",[])) if answer_with_context
                else answer(q,index))
        effective=result.get("retrieval_question",q)
        retrieved=retrieve(index,effective)
        expected=item.get("expected_document_ids",[])
        answered=result["status"]=="answered"
        relevant=[s["document_id"] for s in retrieved]
        grounded=False
        if answered and result["sources"]:
            source=result["sources"][0]
            a,z=source.get("evidence_char_start"),source.get("evidence_char_end")
            grounded=(isinstance(a,int) and isinstance(z,int) and
                      docs[source["document_id"]][a:z+1]==source["excerpt"] and
                      (grounded_answer(result,docs) if grounded_answer else source["excerpt"] in result["answer"]) and "[1]" in result["answer"])
        if item.get("should_refuse"):
            passed=not answered and not result["sources"] and (not item.get("expected_status") or result["status"]==item["expected_status"])
        else:
            passed=(answered and grounded and result["sources"][0]["document_id"] in expected and
                    all(t in result["answer"] for t in item.get("expected_all",[])) and
                    (not item.get("expected_any") or any(t in result["answer"] for t in item["expected_any"])))
        rows.append({"id":item["id"],"category":item["category"],"question":q,
                     "retrieval_question":effective,"status":result["status"],"answer":result["answer"],
                     "retrieval_hit":any(d in relevant for d in expected) if expected else None,
                     "grounded":bool(grounded) if answered else None,"should_refuse":bool(item.get("should_refuse")),
                     "passed":bool(passed)})
    categories={}
    for row in rows:
        group=categories.setdefault(row["category"],{"passed":0,"total":0})
        group["passed"]+=row["passed"];group["total"]+=1
    positives=[r for r in rows if not r["should_refuse"]]
    negatives=[r for r in rows if r["should_refuse"]]
    report={"scope":freeze.get("scope","known self-authored regression questions; not independent or clinical QA"),
            "question_set":questions.name,"rubric_version":3,
            "questions_sha256":freeze["sha256"],"questions":len(rows),"passed":sum(r["passed"] for r in rows),
            "positive_answer_rate":sum(r["passed"] for r in positives)/len(positives),
            "refusal_rate":sum(r["passed"] for r in negatives)/len(negatives),
            "retrieval_recall_at_3":sum(r["retrieval_hit"] for r in positives)/len(positives),
            "categories":categories,"duration_seconds":time.monotonic()-started,"rows":rows}
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"已知题回放 {report['passed']}/{len(rows)}，结果：{target}",flush=True)


if __name__=="__main__":main()
