"""Reuse the original pilot diagnostics. Split by whole templates as a sensitivity analysis."""
from training_corpus import *
from opex_v2.io import rows,canonical
from opex_v2.schema import equal,score
from opex_v2.encoding import Codec,serialize
from pilot_review import REVIEW_KEYS
from pilot_shortcuts import shortcuts

VERSION="03" if "03" in sys.argv else "02"
PILOT=BASE/("pilot"+VERSION)
OUT=ROOT/("output/V2_P3_PILOT_"+VERSION)


def prepare(records):
    prepared=[]
    for b in records:
        q=b["query"]
        args,ops,audit=compile_example(b,q)
        line=b["lineage"]
        label="+".join(sorted({l for item in ops["fields"].values() for l in item["labels"]}))
        meta=canonical(b["tool"])
        prepared.append(dict(label=label,group=line["source_group"],template=line["template_id"],
            source=line["source"],tool=b["tool"]["name"],names=" ".join(b["tool"]["parameters"]),
            schema=meta,query=q,surface=f"len{len(q)//15} "+re.sub(r"[\w\s]","",q),
            full=meta+" "+q,writer=" ".join(v["template"][0] for v in b["origins"]),
            batch=line["batch"],paths=" ".join(ops["fields"])))
    return prepared


def diagnostics(records,folder):
    features=prepare(records)
    groups=defaultdict(set)
    for r in features:groups[r["group"]].add(r["label"])
    diff=[x for x in features if x["source"]=="D3_pairs" and len(groups[x["group"]])>1]
    atom=[x for x in features if x["source"]=="D2"]
    result={}
    for tag,items in (("atomic",atom),("different_label_pairs",diff)):
        for split in ("group","template","tool"):
            data=[dict(r,group=r[split]) for r in items]
            metrics=shortcuts(data,extra=("paths",))
            print(tag,split,len(items),{k:round(v["accuracy"],3) for k,v in metrics.items()})
            result[tag+"."+split]=dict(counts=Counter(r["label"] for r in items),metrics=metrics)
    save(folder/"SHORTCUTS.json",result)


def actual(records):
    plan=load(PILOT/"PLAN.json")
    for path,h in plan["files"].items():
        assert digest(ROOT/path)==h,path
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    views={x["id"]:x for p in (PILOT/"blind").glob("*.jsonl") for x in rows(p)}
    assert len(views)==len(records)
    checks=[]
    for b in records:
        q=b["query"]
        example,ops,audit=compile_example(b,q)
        assert views[b["id"]]==review_packet(b,q)
        prompt=codec.prompt(b["tool"],q)
        ids=codec.answer(example["arguments"])
        trace=codec.trajectory(prompt,ids)
        assert len(ids)<=512 and len(ids)+len(prompt.ids)<=4096 and not prompt.warnings
        assert score(serialize(example["arguments"]),example["arguments"],prompt.spec)["correct"]
        assert set(ops["fields"])<={t[0] for t in trace}
        checks.append(dict(id=b["id"],labels=ops["fields"],query=q,arguments=example["arguments"],
                    prompt=len(prompt.ids),tokens=len(ids),lineage=b["lineage"]))
    save(OUT/"CHECKS.jsonl",checks,lines=True)
    print(len(checks),max(x["prompt"] for x in checks),max(x["tokens"] for x in checks))
    diagnostics(records,OUT)


def review():
    gold={x["id"]:x for x in rows(OUT/"CHECKS.jsonl")}
    issues=[]
    results=[]
    for i in range(10):
        name=f"r{i:02}.jsonl"
        view={x["id"] for x in rows(PILOT/"blind"/name)}
        reviewer="aaabbbcccc"[i]
        answers=list(rows(PILOT/"reviews"/reviewer/name))
        assert len(answers)==40 and {x["id"] for x in answers}==view
        for r in answers:
            assert set(r)==REVIEW_KEYS and r["field_evidence"] and r["operation_hypotheses"]
            x=gold[r["id"]]
            matched=equal(x["arguments"],r["arguments"])
            flagged=bool(r["ambiguities"])
            if not matched or flagged:
                issues.append(dict(id=x["id"],question=x["query"],gold=x["arguments"],
                            inferred=r["arguments"],ambiguities=r["ambiguities"],matched=matched))
            results.append(dict(id=x["id"],reviewer=reviewer,matched=matched,flagged=flagged))
    save(OUT/"REVIEW.jsonl",results,lines=True)
    save(OUT/"FLAGS.jsonl",issues,lines=True)
    print(Counter((r["matched"],r["flagged"]) for r in results))


if __name__=="__main__":
    if "review" in sys.argv:review()
    else:actual(list(rows(PILOT/"private.jsonl")))
