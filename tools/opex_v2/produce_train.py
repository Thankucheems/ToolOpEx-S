"""Build candidate TRAIN groups; after QA only approved groups can be exported."""
from training_corpus import *
from opex_v2.io import rows,canonical
from opex_v2.release_language import revise
from itertools import groupby
from copy import deepcopy
from opex_v2.blueprints import execute

def build(pilot=False):
    seed="train.v3.trial" if pilot else "train.v3"
    bank=templates(BANK)
    patterns={loc:phrase for variants in bank.values() for loc,phrase in variants}
    plans=generate(pilot,seed)
    seen={r["query"].casefold() for r in rows(BASE/"pilot02/private.jsonl")}
    if not pilot:seen.update(r["query"].casefold() for r in rows(BASE/"pilot03/private.jsonl"))
    groups=[]
    counts=Counter()
    rerolls=Counter()
    for group,items in groupby(plans,key=lambda x:x["lineage"]["source_group"]):
        base=list(items)
        k=base[0]["lineage"]["category"]
        i=counts[k]
        counts[k]+=1
        variant=None
        if k=="triple":variant=[None,"rolefee","perunit","once"][i%4]
        if k=="E3.2" and i%3==2:variant="percent"
        for attempt in range(150):
            examples=[revise(deepcopy(b),patterns,variant,attempt) for b in base]
            if len(examples)==2:
                assert examples[0]["background"]==examples[1]["background"]
                assert examples[0]["query"]!=examples[1]["query"]
                assert examples[0]["tool"]==examples[1]["tool"]
                assert execute(examples[0])[0]!=execute(examples[1])[0]
            if any(b["query"].casefold() in seen for b in examples):continue
            if any(re.search(r"(?<![\w.])"+re.escape(str(step["result"]))+r"(?!\w|\.\d)",b["query"])
                   for b in examples for f in execute(b)[1].values() for step in [f["steps"][-1]]
                   if step["op"] not in ("copy","select_role","boolean","enum_map","lower_bound")):continue
            break
        else:raise ValueError((k,examples[0]["query"]))
        rerolls[attempt]+=1
        seen.update(b["query"].casefold() for b in examples)
        groups.append(examples)
    random.Random(fingerprint([seed,"batch"])).shuffle(groups)
    print(len(groups),"groups",rerolls)
    for i,group in enumerate(groups):
        for b in group:
            b["lineage"]["batch"]=seed+f".g{i//40:03}"
            yield b


def stage(target,pilot):
    plans=list(build(pilot))
    assert len(plans)==len({r["id"] for r in plans})==(400 if pilot else 16000)
    target.mkdir(exist_ok=False)
    write_ordered(target/"private.jsonl",plans)
    planfiles=[target/"private.jsonl",*BANK.glob("*.tsv"),Path(__file__),ROOT/"tools/opex_v2/training_corpus.py",
                *(ROOT/"repo/opex_v2"/(k+".py") for k in ("language","release_language","scenarios","blueprints","pilot"))]
    blind=[review_packet(b,b["query"]) for b in plans]
    blind.sort(key=lambda x:fingerprint(["blind-v3",x["id"]]))
    if pilot:
        for i in range(10):
            out=target/"blind"/f"r{i:02}.jsonl"
            write_ordered(out,blind[i*40:i*40+40])
            planfiles.append(out)
    save(target/"PLAN.json",dict(pilot=pilot,files={p.relative_to(ROOT).as_posix():digest(p) for p in planfiles}))
    print(Counter(x["lineage"]["source"] for x in plans))


if __name__=="__main__":
    if sys.argv[1:]==["pilot"]:stage(BASE/"pilot03",True)
    elif sys.argv[1:]==["candidate"]:stage(BASE/"train_candidate_01",False)
    else:raise ValueError("choose pilot or candidate")
