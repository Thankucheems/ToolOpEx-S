"""Partition-wide offline audit. Never print confirmation content or examples."""
from panel_build import *
from itertools import combinations
from opex_v2.encoding import Codec,serialize
from opex_v2.schema import score,equal
from opex_v2.natural import leaves

PARTS=SPLIT["partitions"][1:]


def validate_manifest():
    for p,h in load(OUT/"PLAN.json")["files"].items():
        if digest(ROOT/p)!=h:raise ValueError("changed source in manifest")


def signatures(b):
    yield "family",b["scenario"]
    yield "group",b["lineage"]["source_group"]
    yield "id",b["id"]
    yield "query",norm(b["query"])
    yield "tool",b["tool"]["name"]
    yield "anonymous_schema",fingerprint(sorted(canonical(v) for v in b["tool"]["parameters"].values()))
    for v in tuples(b):yield "variables",v


def audits():
    validate_manifest()
    assert not compare()
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    partitions={}
    history=set()
    for b in rows(DATA/"synthetic/TRAIN/blueprints.jsonl"):history.update(signatures(b))
    for f in ("TRAIN","CALIB"):
        for x in rows(DATA/"natural"/f/"examples.jsonl"):
            history.add(("query",norm(x["query"])))
            history.add(("tool",x["tool"]["name"]))
            history.add(("anonymous_schema",fingerprint(sorted(canonical(v) for v in x["tool"]["parameters"].values()))))
    partitions["TRAIN+nativeCALIB"]=history
    summaries={}
    for part in PARTS:
        stats=defaultdict(Counter)
        counts=Counter()
        groups=defaultdict(list)
        sig=set()
        problems=Counter()
        maxp=maxa=0
        for b in rows(TARGET/part/"private.jsonl"):
            l=b["lineage"]
            assert l["partition"]==part and l["family"] in contexts(part)
            assert all(p.startswith(part+".") for p in l["parent_ids"])
            q=b["query"]
            sig.update(signatures(b))
            try:
                row,ops,blue=compile_example(b,q)
                args=row["arguments"]
                p=codec.prompt(b["tool"],q)
                ids=codec.answer(args)
                trace=codec.trajectory(p,ids)
                assert not p.warnings and len(ids)<=512 and len(ids)+len(p.ids)<=4096
                assert set(ops["fields"])==set(dict(leaves(args)))
                assert all(any(v==path and field in p.spans for v,field,state in trace) for path in ops["fields"])
                assert score(serialize(args),args,p.spec)["correct"]
                maxp=max(maxp,len(p.ids))
                maxa=max(maxa,len(ids))
                if re.search(r"\[\[|\{[a-z_]+\}|\bE[1-4]\b|blueprint|expert.id|<\|",q,re.I):
                    problems["unexpected metadata"]+=1
                for j,o in enumerate(b["origins"]):
                    for k in SLOTS[o["kind"]].split():
                        v=b["sources"][f"s{j}_{k}"]
                        if not str(v) in q:problems["missing "+k]+=1
                        if k=="x":
                            low,high=SPLIT["numeric_ranges"][part] if o["shift"] else (11,399)
                            if not low<=v<=high:problems["magnitude shift"]+=1
                groups[l["source_group"]].append((b,args))
                for k in ("panel","family","batch","variant","template_id"):stats[k][l[k]]+=1
                for f in ops["fields"].values():stats["supervision"]["+".join(f["labels"])]+=1
                if l["heldout_chain"]:counts["designated positive"]+=1
                if l["shift"]:counts["range-shift"]+=1
                if l["panel"]=="Atomic":stats["atomic"]["+".join(l["labels"])]+=1
            except Exception as e:
                problems[type(e).__name__]+=1
        for values in groups.values():
            item,arg=values[0]
            panel=item["lineage"]["panel"]
            expected={"Identity":4,"Binding":2,"Counterfactual":2}.get(panel,
                2 if item["lineage"]["pair_id"] else 1)
            if len(values)!=expected:problems["group size"]+=1
            if len(values)==4:
                if [x[0]["lineage"]["variant"] for x in values]!=["base","rename","reorder","paraphrase"]:
                    problems["identity design"]+=1
                if len({x[0]["query"] for x in values[:3]})!=1:problems["identity query"]+=1
                if values[3][0]["query"]==item["query"]:problems["same paraphrase"]+=1
                if any(item["tool"]!=x[0]["tool"] for x in values[2:]):problems["not permutation"]+=1
                if list(item["tool"]["parameters"])!=list(reversed(values[2][0]["tool"]["parameters"])):
                    problems["not reversed"]+=1
                mapped={canonical({k:a[n] for k,n in b["lineage"]["rename"].items() if n in a})
                    for b,a in values}
                if len(mapped)!=1:problems["identity labels"]+=1
            if len(values)==2:
                other,r=values[1]
                if not (item["tool"]==other["tool"] and item["background"]==other["background"] and
                        item["query"]!=other["query"] and not equal(arg,r)):
                    problems["invalid contrast"]+=1
                if any(v!=other["sources"][k] for k,v in item["sources"].items() if not k.endswith("_decision")):
                    problems["facts drift"]+=1
        idx=SPLIT["panels"]["columns"].index(part)
        for panel,n in stats["panel"].items():
            unit,*sizes=SPLIT["panels"][panel]
            assert n==sizes[idx-1]*{"group":4,"pair":2,"item":1}[unit]
        assert len(stats["panel"])==6
        assert len(set(stats["atomic"].values()))==1
        summaries[part]=dict(counts=counts,by_key=stats,groups=len(groups),problems=problems,
            max_prompt=maxp,max_answer=maxa,signatures=Counter(k for k,v in sig))
        print(part,len(groups),maxp,maxa,dict(problems))
        partitions[part]=sig
    cross={p+"-"+q:Counter(k for k,v in partitions[p]&partitions[q]) for p,q in combinations(partitions,2)}
    print(cross)
    ok=not any(s["problems"] for s in summaries.values()) and not any(cross.values())
    save(OUT/"PROGRAM.json",dict(summaries=summaries,cross=cross,passed=ok,source=digest(__file__)))
    if not ok:raise ValueError("unresolved panel checks")


if __name__=="__main__":audits()
