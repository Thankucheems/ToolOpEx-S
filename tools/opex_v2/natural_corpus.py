"""D1 immutable raw-pool inventory, operation evidence and independent review sampling."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import re

from training_corpus import ROOT,BASE,write_ordered
from inventory import norm
from opex_v2.io import rows,load,save,digest,fingerprint
from opex_v2.schema import schema,valid
from opex_v2.natural import annotate,leaves

P0=ROOT/"output/V2_P0_20261213"
P1=ROOT/"output/V2_P1_REACH_02"
OUT=ROOT/"output/V2_P5_NATURAL_01"
SOURCE=ROOT/"data/CYCLE3_DATA/TRAIN.jsonl"
CANDIDATE=BASE/"natural_candidate_01"
EXCLUDE={"empty sentinel","unseen entity code","unseen numeric entity","unanchored date","order contradiction"}


def records():
    assert digest(SOURCE)==load(P0/"D1_INVENTORY.json")["sha256"]
    grouped={r["id"]:r for r in rows(P0/"D1_ASSIGNMENTS.jsonl")}
    issues={r["id"] for r in rows(P1/"ISSUES.jsonl")}
    data=list(rows(SOURCE))
    assert len(grouped)==len(data)==19285
    duplicates=defaultdict(list)
    def identity(r):return fingerprint([r["tool"],norm(r["query"])])
    for r in data:duplicates[identity(r)].append(r)
    for r in data:
        uid=r["query_id"]
        group=grouped[uid]
        assert fingerprint(r)==group["source_hash"]
        part=group["partition"]
        spec,warnings=schema(r["tool"])
        reasons=set()
        labels={}
        if not valid(r["arguments"],spec):reasons.add("schema conflict")
        assert (uid in issues)==bool(reasons)
        if not reasons:
            labels=annotate(r,spec)
            assert set(labels)=={path for path,value in leaves(r["arguments"]) if path}
            reasons.update(z["reason"] for z in labels.values() if z["reason"] in EXCLUDE)
            for path,z in labels.items():
                assert z["active"]==(z["confidence"]=="A")
                if z["active"]:assert z["sources"] and z["labels"]
                for source in z["sources"]:assert r["query"][source["begin"]:source["end"]]==source["text"]
        dup=duplicates[identity(r)]
        if len({fingerprint(item["arguments"]) for item in dup})>1:reasons.add("conflicting answers")
        elif uid!=dup[0]["query_id"]:reasons.add("repeated input")
        if part=="CALIB":
            # Preserve the entire assigned denominator, including invalid references.
            disposition="calibration"
        else:disposition="quarantine" if reasons else "train"
        yield dict(id=uid,family=group["family"],source_group=group["group"],partition=part,
            source_sha=group["source_hash"],warnings=warnings,reasons=sorted(reasons),status=disposition,
            fields=labels,example=dict(id=uid,query=r["query"],arguments=r["arguments"],tool=r["tool"]))


def sampling(data):
    strata=defaultdict(list)
    for x in data:
        if x["status"]=="calibration":continue
        for path,f in x["fields"].items():
            if x["status"]=="quarantine":continue
            name=f["reason"] if f["active"] else f["confidence"]
            strata[name].append((x["id"],path))
        if x["status"]=="quarantine":strata["quarantine"].append((x["id"],None))
    examples={x["id"]:x["example"] for x in data}
    selected=defaultdict(list)
    report={}
    for k,options in sorted(strata.items()):
        # Sample leaves uniformly within each rule. Collisions on a request share a review.
        count=40 if k in ("literal quotation","literal and local role","B","C","quarantine") else 22
        sample=sorted(options,key=lambda a:fingerprint(["blind.D1.1",k,*a]))[:count]
        for uid,path in sample:selected[uid].append(dict(rule=k,path=path))
        report[k]=dict(population=len(options),sampled=len(sample))
    save(OUT/"SAMPLING.json",dict(strata=report,selected=selected))
    blinded=[]
    for uid in selected:
        x=examples[uid]
        key=fingerprint(["D1.1.anonymous",uid])[:20]
        blinded.append(dict(id=key,query=x["query"],tool=x["tool"]))
    blinded.sort(key=lambda z:z["id"])
    assert len({z["id"] for z in blinded})==len(blinded)
    for i in range(3):
        write_ordered(CANDIDATE/"blind"/("abc"[i]+".jsonl"),blinded[i::3])
    print(len(blinded),report)


def prepare():
    data=list(records())
    counts=defaultdict(Counter)
    for r in data:
        tag=r["status"]
        counts[tag]["rows"]+=1
        counts[tag].update(r["reasons"])
        counts[tag]["invalid_default"]+=int(any(w[1]=="invalid default" for w in r["warnings"]))
        for f in r["fields"].values():
            counts[tag][f["confidence"]]+=1
            counts[tag]["+".join(f["labels"]) or "unlabeled"]+=1
    CANDIDATE.mkdir(exist_ok=False)
    write_ordered(CANDIDATE/"private.jsonl",data)
    sampling(data)
    save(OUT/"PLAN.json",dict(counts=counts,files={p.relative_to(ROOT).as_posix():digest(p) for p in
           [SOURCE,P0/"D1_ASSIGNMENTS.jsonl",P1/"ISSUES.jsonl",Path(__file__),ROOT/"repo/opex_v2/natural.py",
            OUT/"SAMPLING.json",CANDIDATE/"private.jsonl",*(CANDIDATE/"blind").glob("*.jsonl")]}))
    print(dict(counts))


if __name__=="__main__":prepare()
