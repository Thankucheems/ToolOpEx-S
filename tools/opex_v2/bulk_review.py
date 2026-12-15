"""Blind TRAIN QA. Split only between whole 40-group batches. No labels in the packet."""
from training_corpus import *
from opex_v2.io import rows,canonical
from opex_v2.schema import equal
from math import ceil

CANDIDATE=BASE/"train_candidate_01"
OUT=ROOT/"output/V2_P4_TRAIN_01"
ALLOWED={"id","tool","query"}
REVIEW={"id","arguments","field_evidence","operation_hypotheses","ambiguities"}


def distribute():
    groups=defaultdict(list)
    for b in rows(CANDIDATE/"private.jsonl"):
        groups[b["lineage"]["batch"]].append(review_packet(b,b["query"]))
    counts=Counter()
    index={}
    for i,(batch,records) in enumerate(sorted(groups.items())):
        team="abc"[i%3]
        name=f"batch{i:03}.jsonl"
        assert all(set(b)==ALLOWED for b in records)
        records.sort(key=lambda x:fingerprint(["independent",x["id"]]))
        target=CANDIDATE/"blind"/team/name
        write_ordered(target,records)
        counts[team]+=len(records)
        index[name]=dict(team=team,sha256=digest(target),size=len(records),batch=batch,
                         inspect=max(5,ceil(.1*len(records))))
    assert len(groups)==350 and sum(counts.values())==16000
    save(OUT/"BLIND_INDEX.json",index)
    print(counts,Counter((r["team"],r["inspect"]) for r in index.values()))


def assess():
    idx=load(OUT/"BLIND_INDEX.json")
    bmap={b["id"]:b for b in rows(CANDIDATE/"private.jsonl")}
    summary=Counter()
    issues=[]
    for name,meta in idx.items():
        team=meta["team"]
        path=CANDIDATE/"blind"/team/name
        assert digest(path)==meta["sha256"]
        req={b["id"]:b for b in rows(path)}
        answer=list(rows(CANDIDATE/"reviews"/team/name))
        assert len(answer)==len(req) and {r["id"] for r in answer}==set(req)
        for r in answer:
            assert set(r)==REVIEW and r["field_evidence"] and r["operation_hypotheses"]
            b=bmap[r["id"]]
            assert req[r["id"]]==review_packet(b,b["query"])
            gold=compile_example(b,b["query"])[0]["arguments"]
            status="ambiguous" if r["ambiguities"] else "clear"
            if not equal(gold,r["arguments"]):status="disagreement"
            summary[status]+=1
            if status!="clear":
                issues.append(dict(id=r["id"],batch=name,query=b["query"],origins=b["origins"],
                               group=b["lineage"]["source_group"],reference=gold,inferred=r["arguments"],
                               ambiguities=r["ambiguities"],status=status))
    save(OUT/"FLAGS.jsonl",issues,lines=True)
    save(OUT/"REVIEW_SUMMARY.json",summary)
    print(summary)


if __name__=="__main__":
    if sys.argv[1:]==["pack"]:distribute()
    elif sys.argv[1:]==["assess"]:assess()
    else:raise ValueError("pack or assess")
