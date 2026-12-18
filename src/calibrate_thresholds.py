"""Exploratory class logit thresholds; original dev set was used for epoch choice."""
import argparse
import gzip
import json
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from .data import TYPES, load_records, validate_record

GRID=(-2.,-1.5,-1.,-.5,0.,.5,1.,1.5,2.)


def metric(tp,pred,gold):
    p=tp/pred if pred else 0.
    r=tp/gold if gold else 0.
    return {"tp":int(tp),"pred":int(pred),"gold":int(gold),"precision":p,"recall":r,"f1":2*tp/(pred+gold) if pred+gold else 0.}


def predictions(scores,thresholds):
    return {(t,a,b) for t,a,b,s in scores if s>thresholds.get(t,0.)}


def summarize(records,scored,grid=GRID,seed=20261103,counts_path=None):
    gold=[set(validate_record(r)) for r in records]
    counts=np.zeros((len(records),len(TYPES),len(grid),3),dtype=np.int64)
    for row,(truth,scores) in enumerate(zip(gold,scored)):
        for k,t in enumerate(TYPES):
            gt={s for s in truth if s[0]==t}
            for j,threshold in enumerate(grid):
                got={(kind,a,b) for kind,a,b,s in scores if kind==t and s>threshold}
                counts[row,k,j]=[len(gt&got),len(got),len(gt)]
    if counts_path is not None:
        np.savez_compressed(counts_path,counts=counts,grid=np.asarray(grid),types=np.asarray(TYPES),seed=np.asarray(seed))
    order=np.random.default_rng(seed).permutation(len(records))
    calibration,evaluation=order[:len(order)//2],order[len(order)//2:]
    chosen={t:0. for t in TYPES}
    tables={}
    for k,t in enumerate(TYPES):
        tables[t]=[]
        for j,threshold in enumerate(grid):
            tables[t].append({"threshold":threshold,**metric(*counts[calibration,k,j].sum(axis=0))})
        if t in ("sym","ite","dep"):
            chosen[t]=max(tables[t],key=lambda x:(x["f1"],-abs(x["threshold"])))["threshold"]
    def aggregate(rows,settings):
        per={}
        for k,t in enumerate(TYPES):
            j=list(grid).index(settings.get(t,0.))
            per[t]=metric(*counts[rows,k,j].sum(axis=0))
        overall=metric(*(sum(v[key] for v in per.values()) for key in ("tp","pred","gold")))
        return {"micro":overall,"per_type":per}
    diagnostics=Counter()
    for i in evaluation:
        base=predictions(scored[i],{})
        new=predictions(scored[i],chosen)
        diagnostics["added_correct"]+=len((new-base)&gold[i])
        diagnostics["added_false_positive"]+=len((new-base)-gold[i])
        diagnostics["removed_correct"]+=len((base-new)&gold[i])
        diagnostics["removed_false_positive"]+=len((base-new)-gold[i])
        for kind,a,b in gold[i]-new:
            diagnostics["remaining_same_type_boundary_overlap" if any(t==kind and a<=d and c<=b for t,c,d in new) else "remaining_without_same_type_overlap"]+=1
    return {"scope":"exploratory internal split of validation already used for epoch selection; not an independent test",
            "seed":seed,"calibration_rows":calibration.tolist(),"evaluation_rows":evaluation.tolist(),
            "threshold_units":"raw logit; strict >; original default 0", "thresholds":chosen,
            "calibration_grid":tables,"calibration_baseline":aggregate(calibration,{}),
            "calibration_selected":aggregate(calibration,chosen),"evaluation_baseline":aggregate(evaluation,{}),
            "evaluation_selected":aggregate(evaluation,chosen),"full_baseline":aggregate(np.arange(len(records)),{}),
            "evaluation_changes":dict(diagnostics)}


def collect(records,model_dir,batch_size,threads):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    from .model import load_model
    from .pipeline import collate, encode_records
    torch.set_num_threads(threads)
    config=json.loads((model_dir/"run.json").read_text(encoding="utf-8"))
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,use_fast=True)
    model=load_model(model_dir,torch.device("cpu"))
    scores=[{} for _ in records]
    start_time=time.monotonic()
    with torch.inference_mode():
        for base in range(0,len(records),128):
            chunk=records[base:base+128]
            inputs=[{"text":r["text"],"entities":[]} for r in chunk]
            prepared=encode_records(inputs,tokenizer,config["max_length"],config["window_size"],config["overlap"])
            for batch in DataLoader(prepared,batch_size=batch_size,collate_fn=collate):
                logits=model(batch["input_ids"],batch["attention_mask"],batch["offsets"])
                for b,k,a,z in (logits>min(GRID)).nonzero(as_tuple=False).tolist():
                    row=base+batch["source_row"][b]
                    start=batch["base"][b]+int(batch["offsets"][b,a,0])
                    end=batch["base"][b]+int(batch["offsets"][b,z,1])-1
                    key=(TYPES[k],start,end)
                    score=float(logits[b,k,a,z])
                    scores[row][key]=max(score,scores[row].get(key,-1e12))
            print(f"阈值候选 {min(base+128,len(records))}/{len(records)}，{time.monotonic()-start_time:.1f}s",flush=True)
    result=[[(*key,value) for key,value in row.items()] for row in scores]
    # Verify against saved exact-span predictions, not just aggregate F1.
    reference=load_records(model_dir/"dev_predictions.json")
    if len(reference)!=len(records):
        raise ValueError("保存预测的条数与验证数据不一致")
    mismatches=[i for i,(r,ref,score) in enumerate(zip(records,reference,result))
                if r["text"]!=ref["text"] or predictions(score,{})!=set(validate_record(ref))]
    if mismatches:
        raise ValueError(f"默认阈值与保存预测在 {len(mismatches)} 行不一致，不能继续比较")
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dev",default="data/CMeEE_dev.json")
    parser.add_argument("--model-dir",default="outputs/best")
    parser.add_argument("--cache",default="outputs/private_threshold_scores.jsonl.gz")
    parser.add_argument("--output",default="reports/ner_threshold_calibration.json")
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--cpu-threads",type=int,default=4)
    args=parser.parse_args()
    records=load_records(args.dev)
    cache=Path(args.cache)
    data_hash=sha256(Path(args.dev).read_bytes()).hexdigest()
    model_hash=sha256((Path(args.model_dir)/"model.pt").read_bytes()).hexdigest()
    if cache.exists():
        with gzip.open(cache,"rt",encoding="utf-8") as f:
            header=json.loads(next(f)); scores=[json.loads(line) for line in f]
        if header!={"dev_sha256":data_hash,"model_sha256":model_hash} or len(scores)!=len(records):
            raise ValueError("阈值缓存不匹配当前数据与模型")
    else:
        scores=collect(records,Path(args.model_dir),args.batch_size,args.cpu_threads)
        cache.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(cache,"wt",encoding="utf-8") as f:
            f.write(json.dumps({"dev_sha256":data_hash,"model_sha256":model_hash})+"\n")
            for row in scores:f.write(json.dumps(row)+"\n")
    summary=summarize(records,scores,counts_path=Path(args.output).with_suffix('.npz'))
    summary.update(dev_sha256=data_hash,model_sha256=model_hash)
    Path(args.output).write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    out=Path("configs/ner_thresholds_experimental.json");out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"thresholds":summary["thresholds"],"scope":summary["scope"],"units":"logit"},ensure_ascii=False,indent=2),encoding="utf-8")
    print("evaluation",summary["evaluation_baseline"]["micro"],summary["evaluation_selected"]["micro"],flush=True)


if __name__=="__main__":main()
