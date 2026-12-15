"""Accept only independently matched rows. Main process receives summary counts for CONFIRM."""
from panel_audit import *
import json
from math import ceil

PUBLIC=DATA/"evaluation"
REVIEW_KEYS={"id","arguments","field_evidence","operation_hypotheses","ambiguities"}


def check(part):
    base=TARGET/part
    log=canonical(load(base/"reviews/REVIEW_LOG.json"))
    all_blind={}
    issues=[]
    for file in sorted((base/"blind").glob("*.jsonl")):
        req=list(rows(file))
        answers=list(rows(base/"reviews"/file.name))
        assert len(req)==len(answers)
        assert all(x["id"] in log for x in req[:min(5,len(req))])
        by_id={a["id"]:a for a in answers}
        assert set(by_id)=={x["id"] for x in req}
        for b in req:
            uid=b["id"]
            assert uid not in all_blind
            r=by_id[uid]
            assert set(r)==REVIEW_KEYS and r["field_evidence"] and r["operation_hypotheses"]
            all_blind[uid]=(b,r,file.name)
    review_stats=Counter()
    batch=defaultdict(Counter)
    affected=Counter()
    checked=0
    for b in rows(base/"private.jsonl"):
        uid=b["id"]
        visible,r,source=all_blind.pop(uid)
        assert visible==review_packet(b,b["query"])
        gold=execute(b)[0]
        ok=equal(gold,r["arguments"])
        flag=bool(r["ambiguities"])
        key="mismatch" if not ok else "ambiguous" if flag else "agree"
        batch[source][key]+=1
        review_stats[key]+=1
        if not equal(gold,r["arguments"],strict=True) and ok:review_stats["number_form"]+=1
        if key!="agree":
            issues.append(dict(id=uid,group=b["lineage"]["source_group"],batch=source,query=b["query"],
                expected=gold,observed=r["arguments"],issues=r["ambiguities"],patterns=b["origins"]))
            for o in b["origins"]:affected[o["kind"]+"."+str(o["pattern"])]+=1
        checked+=1
    assert not all_blind
    report=dict(partition=part,total=checked,groups_flagged=len({r["group"] for r in issues}),
        summary=review_stats,by_batch=batch,affected=affected,
        reviews={f.name:digest(f) for f in (base/"reviews").glob("*.json*")})
    print(part,checked,dict(review_stats),"flagged groups",report["groups_flagged"])
    # Files stay in the producer's area. No release in the presence of unresolved cases.
    return issues,report


def assess(parts):
    validate_manifest()
    assert load(OUT/"PROGRAM.json")["passed"]
    for part in parts:
        issues,report=check(part)
        save(TARGET/part/"issues.private.jsonl",issues,lines=True)
        save(OUT/(part+".json"),report)


def publish(part):
    approved=load(OUT/(part+".json"))
    issues,report=check(part)
    assert not issues and approved==report
    products=defaultdict(list)
    for b in rows(TARGET/part/"private.jsonl"):
        row,labels,blue=compile_example(b,b["query"])
        products["examples"].append(row)
        products["lineage"].append(b["lineage"])
        products["labels"].append(labels)
    path=PUBLIC/part
    path.mkdir(parents=True,exist_ok=False)
    files={}
    for k,v in products.items():
        write_ordered(path/(k+".jsonl"),v)
        files[k]=digest(path/(k+".jsonl"))
    save(path/"MANIFEST.json",dict(partition=part,files=files,rows=len(products["examples"]),
         plan=digest(OUT/"PLAN.json"),program=digest(OUT/"PROGRAM.json"),
         review=digest(OUT/(part+".json")),sealed_until_freeze=part=="CONFIRM"))


if __name__=="__main__":
    assert set(sys.argv[2:])<=set(PARTS) and sys.argv[2:]
    if sys.argv[1]=="check":assess(sys.argv[2:])
    elif sys.argv[1]=="publish":
        validate_manifest()
        for p in sys.argv[2:]:publish(p)
    else:raise ValueError("check/publish and partition list")
