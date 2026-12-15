"""Generate independent panels offline. CONFIRM is never printed or used for selection."""
from collections import Counter,defaultdict
from pathlib import Path
import re
import sys
from itertools import groupby

from training_corpus import ROOT,BASE as DATA,SPLIT,write_ordered
from opex_v2.io import rows,load,save,canonical,digest
from opex_v2.panel_logic import *
from opex_v2.blueprints import review_packet,compile_example
from panel_templates import FOLDER,edited,compare
from inventory import norm

OUT=ROOT/"output/V2_P6_PANELS_01"
TARGET=FOLDER/"v1"
BACK={
 "CALIB":["I'm calling about the {job} in support file {ticket}.","The {job} is on page {page} of our ledger.",
          "I'm at desk {page}, following up on ticket {ticket}.","Here is a change for the {job} from queue {page}."],
 "DEV":["Desk {page} handoff, case {ticket}.","Working from the {job} worksheet on page {page}.",
        "Worklist item {page} concerns this {job}.","Shift notes for support case {ticket} follow."],
 "ANALYSIS":["I've got file {ticket} in front of me.","I just found our {job} on line {page} of the register.",
             "I'm following up on my call to extension {page}.","My correspondence was filed under {ticket}."],
 "CONFIRM":["I am writing in connection with inquiry {ticket}.","I was directed here by the team at counter {page}.",
            "I have a correction to the {job} listed on page {page} of my statement.",
            "My earlier correspondence has tracking number {ticket}."]}


def tuples(b):
    """Complete ordered sets of variable numeric operands for each factual clause."""
    src=b["sources"]
    for j in range(len(b["origins"])):
        prefix=f"s{j}_"
        nums=tuple(src[prefix+t] for t in "xyz" if prefix+t in src)
        if len(nums)>=2:
            yield nums
            if len(nums)>2:yield nums[:2]
    if "base" in src:yield (src["base"],src["fee"],src["units"])
    if "points" in src:yield (src["price"],src["points"])
    if "people" in src and "credit" in src:
        for p in src["people"]:yield (p["value"],src["credit"])


def contexts(part):
    return SPLIT["pools"][part]


def candidate(bank,part,panel,i,domain,rng,attempt):
    ctx=scenario(domain)
    tool,keys,access=panel_tool(domain)
    kinds,paired=plan(part,panel,i,rng)
    identity=panel=="Identity"
    rng.shuffle(kinds)
    clauses=[]
    backgrounds=[0,1,2,3]
    template=rng.choice(backgrounds)
    bg=dict(page=rng.randint(11,399),ticket=tags(rng),job=ctx["job"])
    enough_noise=panel=="Mixed" or (not all("x" in SLOTS[k] for k in kinds) and any(
        k in ACCESS or k=="notify" for k in kinds))
    prefix=BACK[part][template].format(**bg) if enough_noise or attempt or rng.random()<.5 else ""
    for kind in kinds:
        shift=i%3==1 and "x" in SLOTS[kind]
        bounds=SPLIT["numeric_ranges"][part] if shift else (11,399)
        v=fact_values(kind,ctx,access,rng,bounds)
        if kind=="floor" and v["y"]>bounds[1]:return []
        if kind=="threshold" and v["z"]>bounds[1]:return []
        side=rng.randrange(2) if kind=="notify" or (kind=="role" and not paired) else 0
        clauses.append((kind,v,rng.randrange(2),side,shift))
    variants=["base","rename","reorder","paraphrase"] if identity else (
        ["original","contrast"] if paired else ["single"])
    group=f"{part}.{domain}."+fingerprint([part,panel,i,"panel.1"])[:16]
    items=[]
    for variant in variants:
        tool,keys,access=panel_tool(domain,variant=="rename",variant=="reorder")
        origins=[]
        text=[]
        src,tree={},{}
        for j,(kind,v,pattern,default,shift) in enumerate(clauses):
            side=int(variant=="contrast") if paired else default
            idx=1-pattern if variant=="paraphrase" else pattern
            sentence=CHOICE.sub(lambda m:m.group(1+side),bank[kind][idx]).format(**v)
            if not sentence.endswith((".","?","!")):raise ValueError((part,kind))
            text.append(sentence)
            s,t=bind(kind,v,side,keys,access,f"s{j}_")
            assert not set(t)&set(tree)
            src.update(s)
            tree.update(t)
            origins.append(dict(kind=kind,pattern=idx,side=side,shift=shift))
        q=" ".join(([prefix] if prefix else [])+text)
        uid=fingerprint([group,variant,q])[:24]
        b=dict(id=uid,scenario=domain,tool=tool,sources=src,tree=tree,origins=origins,
               background=prefix,query=q)
        args,leaves=execute(b)
        chains=[[s["op"] for s in f["steps"]] for f in leaves.values()]
        labels=sorted({x for z in leaves.values() for x in z["labels"]})
        if panel=="Atomic":assert labels==["E"+str(1+i%4)]
        if panel=="Composition" and not paired:assert len(labels)>=2
        reserved=[]
        for p,hold in SPLIT["held_out_ordered_chains"].items():
            for h in hold:
                if any(c[k:k+len(h)]==h for c in chains for k in range(len(c))):reserved.append(p)
        assert reserved==([part] if variant=="original" and panel=="Composition" else [])
        parents=[part+"."+t["kind"]+"."+str(t["pattern"]) for t in origins]
        if prefix:parents.append(part+".background."+str(template))
        line=dict(id=uid,panel=panel,partition=part,family=domain,source_group=group,
            pair_id=group if paired else None,variant=variant,parent_ids=parents,combination=chains,
            generator="panel.1",template_id=part+"."+"+".join(t["kind"]+str(t["pattern"]) for t in origins),
            batch=f"{part}.{panel}.{i//32:03}",heldout_chain=bool(reserved),
            shift=any(c["shift"] for c in origins),labels=labels,rename=keys if identity else {})
        b["lineage"]=line
        if any(re.search(r"(?<![\w.])"+re.escape(str(s["result"]))+r"(?!\w|\.\d)",q)
               for f in leaves.values() for s in [f["steps"][-1]]
               if s["op"] not in ("copy","select_role","boolean","enum_map","lower_bound")):return []
        items.append((b,args))
    if paired:
        (l,a),(r,b)=items
        if a==b or l["query"]==r["query"]:return []
        if re.sub(r"[\w\s]","",l["query"])!=re.sub(r"[\w\s]","",r["query"]):
            raise ValueError((part,kinds,"asymmetric punctuation",clauses[0][2]))
        rng.shuffle(items)
    if identity:
        def undo(b,a):
            return {k:a[v] for k,v in b["lineage"]["rename"].items() if v in a}
        assert len({canonical(undo(b,a)) for b,a in items})==1
        assert len({b["query"] for b,a in items})==2
        assert len({tuple(b["tool"]["parameters"]) for b,a in items})==3
    return [b for b,a in items]


def build(part,used,queries):
    bank=edited(part)
    index=SPLIT["panels"]["columns"].index(part)
    rng=random.Random(fingerprint(["p6",part,1]))
    data=[]
    groupings=Counter()
    schedules={}
    current=set()
    local=set()
    for panel,target in SPLIT["panels"].items():
        if panel=="columns":continue
        count=target[index]
        if panel=="Composition":count=2*count//3
        for i in range(count):
            stratum=panel+"."+str(i%4) if panel in ("Atomic","Identity") else panel
            if stratum not in schedules:
                schedules[stratum]=list(contexts(part))
                rng.shuffle(schedules[stratum])
            pool=schedules[stratum]
            domain=pool[groupings[stratum]%len(pool)]
            groupings[stratum]+=1
            for attempt in range(1000):
                group=candidate(bank,part,panel,i,domain,rng,attempt)
                if not group:continue
                numeric=set(tuples(group[0]))
                if numeric&used:continue
                rendered={norm(x["query"]) for x in group}
                if not rendered.isdisjoint(queries) or not rendered.isdisjoint(local):continue
                break
            else:raise ValueError((part,panel,i,"no valid realization"))
            data.extend(group)
            current.update(numeric)
            local.update(rendered)
    used.update(current)
    queries.update(local)
    assert len(data)==len({b["id"] for b in data})
    return data


def stage():
    hits=compare()
    if hits:raise ValueError(("templates",hits))
    queries=set()
    used=set()
    for p in ("natural/TRAIN","natural/CALIB","synthetic/TRAIN"):
        for r in rows(DATA/p/"examples.jsonl"):queries.add(norm(r["query"]))
    for b in rows(DATA/"synthetic/TRAIN/blueprints.jsonl"):used.update(tuples(b))
    content={}
    for part in SPLIT["partitions"][1:]:
        data=build(part,used,queries)
        print(part,len(data),len({b["lineage"]["source_group"] for b in data}))
        content[part]=data
    return content


def prepare():
    data=stage()
    TARGET.mkdir(exist_ok=False)
    files=[ROOT/"repo/opex_v2"/(name+".py") for name in ("panel_logic","panel_scenarios","blueprints")]
    files+=[Path(__file__),ROOT/"tools/opex_v2/panel_templates.py",DATA/"contracts/SPLIT_PLAN.json"]
    stats={}
    for part,items in data.items():
        base=TARGET/part
        write_ordered(base/"private.jsonl",items)
        files.extend([base/"private.jsonl",*(FOLDER/part).glob("*.tsv")])
        blind=[review_packet(b,b["query"]) for b in items]
        blind.sort(key=lambda b:fingerprint(["P6.blind",b["id"]]))
        for i in range(0,len(blind),50):
            p=base/"blind"/f"r{i//50:03}.jsonl"
            write_ordered(p,blind[i:i+50])
            files.append(p)
        stats[part]=dict(rows=len(items),groups=len({b["lineage"]["source_group"] for b in items}),
                        panels=Counter(b["lineage"]["panel"] for b in items))
    save(OUT/"PLAN.json",dict(counts=stats,files={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


if __name__=="__main__":prepare()
