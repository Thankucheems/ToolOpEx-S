"""TRAIN-only controlled synthesis. Sample the schema independently of the operation."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.io import load,digest,save,fingerprint
from opex_v2.language import templates,instantiate,PAIRS,MEANING
from opex_v2.scenarios import DOMAINS,make_tool
from opex_v2.blueprints import review_packet,compile_example

BASE=ROOT/"data/TOOLOPEX_V2/v1"
SPLIT=load(BASE/"contracts/SPLIT_PLAN.json")["synthetic"]
BANK=BASE/"language_train/revised"
ATOMIC=[
    [(600,"literal quantity verbatim bit refund:1 calendar:1 rate:1"),(600,"role:0 role:1"),
     (400,"memo"),(400,"literal case:1")],
    [(600,"private public internal"),(400,"alert:0 alert:1"),
     (500,"cost_asc cost_desc date_asc date_desc"),(500,"urgent routine defer")],
    [(500,"sum refund"),(500,"times share"),(500,"diff sum share"),(500,"floor length")],
    [(500,"calendar"),(500,"rate fixed"),(500,"case"),(500,"join")]]
D4=["two","many","double","triple","nested"]
POOLS=[
    ["literal","case","case:1","join"],
    ["calendar","calendar:1"],
    ["alert:0","alert:1","bit"],
    ["verbatim",*MEANING],
    ["role:0","role:1","memo","initials"],
    ["quantity","refund","refund:1","rate","rate:1","sum","share","times","diff","floor","length"]]


def write_ordered(path,items):
    # Canonical sorted dictionaries would destroy the intended field-order experiment.
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="\n") as f:
        for item in items:
            f.write(json.dumps(item,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


def strata(pilot):
    for j,parts in enumerate(ATOMIC):
        for i,(count,kinds) in enumerate(parts):
            yield "D2",f"E{j+1}.{i}",10 if pilot else count,kinds.split()
    counts=SPLIT["pilot" if pilot else "training"]
    for k,n in zip(PAIRS,counts["D3_pairs"],strict=True):
        yield "D3_pairs",k,n,[k]
    for k,n in zip(D4,counts["D4"],strict=True):
        yield "D4",k,n,[]


def generate(pilot=True,seed="train.p2"):
    assert set(DOMAINS)==set(SPLIT["pools"]["TRAIN"])
    rng=random.Random(seed)
    bank=templates(BANK)
    schemas=[(d,v) for d in DOMAINS for v in range(2)]
    shifts=[x for s in SPLIT["held_out_ordered_chains"].values() for x in s]
    rng.shuffle(schemas)
    seen=set()
    use=Counter()
    atom=Counter()
    counter=0
    for source,cat,n,pool in strata(pilot):
        for i in range(n):
            counter+=1
            if source=="D2":
                label=cat[:2]
                index=atom[label]
                atom[label]+=1
            else:index=counter
            domain,version=schemas[index%len(schemas)]
            tool,names=make_tool(domain,version)
            paired=source=="D3_pairs"
            for attempt in range(500):
                if pool:
                    requests=[pool[i%len(pool)]]
                elif cat=="double":requests=[["initials","totaltext"][i%2]]
                elif cat=="triple":requests=["nettext"]
                elif cat=="nested":requests=["lines"]
                else:
                    size=2 if cat=="two" else 3+i%3
                    requests=[rng.choice(xs) for xs in rng.sample(POOLS,size)]
                    if "join" in requests and (set(requests)&(set(MEANING)|{"alert:0","alert:1"})):continue
                clauses=[]
                for entry in requests:
                    kind,_,side=entry.partition(":")
                    variants=bank[kind]
                    options=sorted(variants,key=lambda p:(use[source,p[0]],rng.random()))
                    idx=0 if attempt<15 else rng.randrange(len(options))
                    clauses.append((kind,int(side or 0),options[idx]))
                rows=instantiate(domain,tool,names,clauses,paired,rng)
                if any(query.casefold() in seen for b,query,_,_ in rows):continue
                if source=="D4" and cat in ("two","many"):
                    leaves=rows[0][3]
                    if len({tuple(v["labels"]) for v in leaves.values()})<2:continue
                if any(re.search(r"(?<![\w.])"+re.escape(str(step["result"]))+r"(?![\w.])",q)
                       for b,q,a,leaves in rows for f in leaves.values() for step in [f["steps"][-1]]
                       if step["op"] not in ("copy","select_role","boolean","enum_map","lower_bound")):continue
                break
            else:raise ValueError((source,cat,domain,i,requests))
            for _,_,(loc,_) in clauses:use[source,loc]+=1
            group="TRAIN."+domain+"."+fingerprint([seed,source,cat,i])[:16]
            if paired and rng.randrange(2):rows.reverse()
            for b,q,args,leaves in rows:
                seen.add(q.casefold())
                ops=[[s["op"] for s in v["steps"]] for v in leaves.values()]
                assert not any(c[j:j+len(h)]==h for h in shifts for c in ops for j in range(len(c)))
                if source=="D2":assert [v["labels"] for v in leaves.values()]==[[label]]
                uid=fingerprint([seed,group,q])[:24]
                parents=[t["template"] for t in b["origins"]]
                l=dict(id=uid,partition="TRAIN",family=domain,tool_version=version,source=source,
                    source_group=group,parent_ids=["TRAIN.language."+p for p in parents],
                    pair_id=group if paired else None,category=cat,
                    template_id="TRAIN."+"+".join(sorted(parents)),combination=ops,
                    batch=seed+"."+str((counter-1)//40),generator=seed)
                yield dict(**b,id=uid,lineage=l,query=q)


def trial(target):
    examples=list(generate())
    assert len(examples)==400
    assert len({x["id"] for x in examples})==400
    assert len({x["lineage"]["source_group"] for x in examples})==340
    target.mkdir(exist_ok=False)
    write_ordered(target/"private.jsonl",examples)
    blind=[review_packet(b,b["query"]) for b in examples]
    blind.sort(key=lambda b:fingerprint(["review-v2",b["id"]]))
    assert all(set(b)=={"id","tool","query"} for b in blind)
    # Compact dictionary for repeated tools. Include only the rendered tool and query.
    for i in range(10):
        part=blind[40*i:40*i+40]
        tools={b["tool"]["name"]:b["tool"] for b in part}
        assert all(tools[b["tool"]["name"]]==b["tool"] for b in part)
        write_ordered(target/"blind"/f"r{i:02}.jsonl",part)
    save(target/"PLAN.json",dict(pilot="02",files={p.relative_to(ROOT).as_posix():digest(p)
        for p in [*target.rglob("*.jsonl"),*BANK.glob("*.tsv"),Path(__file__),
                  ROOT/"repo/opex_v2/language.py",ROOT/"repo/opex_v2/scenarios.py"]}))
    print(Counter(x["lineage"]["source"] for x in examples))


if __name__=="__main__":
    trial(BASE/"pilot02")
