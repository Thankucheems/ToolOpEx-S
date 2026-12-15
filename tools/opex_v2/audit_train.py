"""Hard checks for every synthetic row, regardless of the independent solver."""
from bulk_review import *
from inventory import norm
from opex_v2.encoding import Codec,serialize
from opex_v2.schema import score
from opex_v2.blueprints import LABEL


def validate(source,out=OUT,collect=False):
    for rel,sha in load(source/"PLAN.json")["files"].items():
        assert digest(ROOT/rel)==sha,rel
    held=[h for chains in SPLIT["held_out_ordered_chains"].values() for h in chains]
    data=ROOT/"data/CYCLE3_DATA/TRAIN.jsonl"
    natural=set()
    tools=set()
    for row in rows(data):
        natural.add(norm(row["query"]))
        tools.add(row["tool"]["name"])
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    summary=defaultdict(Counter)
    groups=defaultdict(list)
    seen=set()
    seen_ids=set()
    scores=[]
    mismatches=[]
    for b in rows(source/"private.jsonl"):
        line=b["lineage"]
        q=b["query"]
        k=norm(q)
        assert k not in seen and k not in natural and b["tool"]["name"] not in tools,b["id"]
        assert b["id"] not in seen_ids and line["id"]==b["id"]
        assert line["partition"]=="TRAIN" and line["family"] in DOMAINS and line["parent_ids"]
        assert not re.search(r"\bE[1-4]\b|blueprint|expert.id|<\||\{[a-z_]+\}|\[\[",q,re.I),q
        seen.add(k)
        seen_ids.add(b["id"])
        example,ops,audit=compile_example(b,q)
        gold=example["arguments"]
        p=codec.prompt(b["tool"],q)
        a=codec.answer(gold)
        t=codec.trajectory(p,a)
        assert len(a)<=512 and len(p.ids)+len(a)<=4096 and not p.warnings
        assert score(serialize(gold),gold,p.spec)["correct"]
        for path,leaf in audit["leaves"].items():
            assert any(v==path and s in p.spans for v,s,_ in t)
            seq=[step["op"] for step in leaf["steps"]]
            assert not any(seq[j:j+len(h)]==h for h in held for j in range(len(seq)))
            assert all(k in b["sources"] for k in leaf["sources"])
            assert sorted(set(LABEL[op] for op in seq))==ops["fields"][path]["labels"]
            summary["operations"]["+".join(seq)]+=1
            summary["label_sets"]["+".join(leaf["labels"])]+=1
            for s in leaf["sources"]:
                v=b["sources"][s]
                if s.endswith("intent") or s.endswith("decision"):continue
                if isinstance(v,list):
                    for item in v:
                        if item["role"] not in q or str(item["value"]) not in q:
                            mismatches.append(dict(id=b["id"],source=s,expected=item,query=q,
                                group=line["source_group"],origins=b["origins"]))
                else:assert (str(v).lower() if type(v)==bool else str(v)) in q,(q,s,v)
        if line["category"] in ("double","triple"):
            assert len(audit["leaves"])==1
            assert len(next(iter(audit["leaves"].values()))["steps"])==(2 if line["category"]=="double" else 3)
        if line["source"]=="D2":
            assert len(ops["fields"])==1
            assert next(iter(ops["fields"].values()))["labels"]==[line["category"][:2]]
        for field in ("source","category","family","batch","template_id"):
            summary[field][line[field]]+=1
        for f in line["parent_ids"]:summary["patterns"][f]+=1
        groups[line["source_group"]].append((b,gold))
        scores.append(dict(id=b["id"],prompt=len(p.ids),answer=len(a),n_leaves=len(ops["fields"]),
                           path_token_count=sum(v is not None for v,_,_ in t)))
    for gid,g in groups.items():
        if len(g)==1:assert g[0][0]["lineage"]["pair_id"] is None
        else:
            assert len(g)==2
            (b0,g0),(b1,g1)=g
            assert b0["tool"]==b1["tool"] and b0["background"]==b1["background"] and not equal(g0,g1)
            assert b0["lineage"]["batch"]==b1["lineage"]["batch"]
            assert b0["lineage"]["pair_id"]==b1["lineage"]["pair_id"]==gid
            assert {k:v for k,v in b0["sources"].items() if not k.endswith("decision")}=={
                k:v for k,v in b1["sources"].items() if not k.endswith("decision")}
    assert len(seen)==16000 and len(groups)==14000
    assert summary["source"]==dict(D2=8000,D3_pairs=4000,D4=4000)
    if mismatches:save(out/"PROGRAM_FLAGS.jsonl",mismatches,lines=True)
    assert collect or not mismatches, len(mismatches)
    save(out/"TOKEN_CHECKS.jsonl",scores,lines=True)
    save(out/"PROGRAM_CHECKS.json",dict(rows=len(seen),groups=len(groups),counts=summary,
        unresolved=len(mismatches),passed=not mismatches,
        max_prompt=max(s["prompt"] for s in scores),max_answer=max(s["answer"] for s in scores),
        mean_length=sum(s["prompt"]+s["answer"] for s in scores)/len(scores),
        leaves=sum(s["n_leaves"] for s in scores),token_checks=digest(out/"TOKEN_CHECKS.jsonl"),
        data=digest(source/"private.jsonl"),script=digest(__file__)))
    print(len(seen),len(groups),len(summary["template_id"]),summary["source"],summary["label_sets"])


if __name__=="__main__":validate(CANDIDATE,collect=True)
