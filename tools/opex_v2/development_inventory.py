"""After D1 and augmented freeze, audit DEV coverage and BFCL question overlaps. Never open TEST."""
from training_corpus import ROOT,BASE,write_ordered,Counter
from inventory import signatures,norm
from opex_v2.io import rows,save,digest,load
from opex_v2.encoding import Codec
from opex_v2.schema import valid

OUT=ROOT/"output/V2_P6_PANELS_01"


def input_signatures(r):
    params=r["tool"]["parameters"]
    if params.get("type")=="object":
        params={k:{"description":"","type":"any",**v} for k,v in params["properties"].items()}
        r=dict(query=r["query"],tool=dict(name=r["tool"]["name"],parameters=params))
    return signatures(r)


def inventory():
    raw=ROOT/"data/CYCLE3_DATA"
    assert digest(raw/"DEV.jsonl")==load(raw/"SPLIT.json")["files"]["DEV"]
    references={}
    for name in ("natural/TRAIN","natural/CALIB","synthetic/TRAIN"):
        references[name]={s for r in rows(BASE/name/"examples.jsonl") for s in signatures(r)}
    bf=BASE/"external/bfcl_v4"
    dev=list(rows(raw/"DEV.jsonl"))
    assert len(dev)==len({x["query_id"] for x in dev})==4140
    assert all(x["split"]=="DEV" for x in dev)
    results={}
    examples=[]
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    lengths=[]
    issues=Counter()
    for r in dev:
        x=dict(id=r["query_id"],tool=r["tool"],query=r["query"],arguments=r["arguments"])
        p=codec.prompt(x["tool"],x["query"])
        ids=codec.answer(x["arguments"])
        lengths.append((len(p.ids),len(ids)))
        if not valid(x["arguments"],p.spec):issues["schema_conflict"]+=1
        else:
            try:codec.trajectory(p,ids)
            except ValueError:issues["parser_conflict"]+=1
        if p.warnings:issues["warnings"]+=1
        if len(ids)>512:issues["answer_long"]+=1
        examples.append(x)
    for name,items in (("native_dev",examples),("bfcl",list(rows(bf/"inputs.jsonl")))):
        summary={}
        for tag,sig in references.items():
            overlap=[dict(id=r["id"],match=sorted(k for k,v in input_signatures(r) if (k,v) in sig)) for r in items]
            summary[tag]=dict(counts=Counter(k for r in overlap for k in r["match"]),ids=[r for r in overlap if r["match"]])
        results[name]=summary
    folder=BASE/"evaluation/NATIVE_DEV"
    folder.mkdir(exist_ok=False)
    write_ordered(folder/"examples.jsonl",examples)
    save(folder/"MANIFEST.json",dict(source=digest(raw/"DEV.jsonl"),examples=digest(folder/"examples.jsonl"),
        rows=len(dev),issues=issues,max_prompt=max(x for x,y in lengths),max_answer=max(y for x,y in lengths)))
    save(OUT/"NATIVE_BFCL_OVERLAP.json",results)
    print(issues,max(x for x,y in lengths),max(y for x,y in lengths))
    for name,v in results.items():print(name,{k:t["counts"] for k,t in v.items()})


if __name__=="__main__":inventory()
