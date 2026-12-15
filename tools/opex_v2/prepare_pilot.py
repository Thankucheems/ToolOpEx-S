"""Construct 400 TRAIN-only blueprints and isolated language task packets."""
from pathlib import Path
import random
import sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.blueprints import execute,writing_packet,review_packet,compile_example
from opex_v2.pilot import primitive,contrast,combined,STYLES
from opex_v2.io import load,save,digest,fingerprint
from opex_v2.encoding import Codec
from opex_v2.schema import score
from opex_v2.encoding import serialize

def plans(s):
    rng=random.Random(20261213)
    held=[ops for v in s["held_out_ordered_chains"].values() for ops in v]
    domains=s["pools"]["TRAIN"]
    seen=set()
    for source,fn in (("D2",primitive),("D3_pairs",contrast),("D4",combined)):
        groups=[]
        for k,count in enumerate(s["pilot"][source]):
            order=domains.copy()
            rng.shuffle(order)
            for i in range(count):
                domain=order[(i%len(order)+i//len(order)*5)%len(order)]
                group=fingerprint([source,k,i,"pilot01"])[:16]
                for attempt in range(100):
                    if attempt and attempt%8==0:
                        domain=rng.choice(domains)
                    raw=fn(domain,k,i,rng)
                    variants=raw if isinstance(raw,list) else [raw]
                    sign=fingerprint([domain,variants[0]["sources"],variants[0]["tool"]])
                    if sign not in seen:break
                else:raise RuntimeError((domain,k,i))
                seen.add(sign)
                if len(variants)==2:
                    assert variants[0]["tool"]==variants[1]["tool"]
                    assert {a:v for a,v in variants[0]["sources"].items() if a!="intent"}=={
                            a:v for a,v in variants[1]["sources"].items() if a!="intent"}
                    assert execute(variants[0])[0]!=execute(variants[1])[0]
                    rng.shuffle(variants)
                style=rng.choice(STYLES)
                for n,b in enumerate(variants):
                    b.update(id=fingerprint([group,n])[:16],style=style)
                    args,leaves=execute(b)
                    for leaf in leaves.values():
                        chain=[step["op"] for step in leaf["steps"]]
                        for h in held:
                            assert all(chain[j:j+len(h)]!=h for j in range(len(chain)-len(h)+1))
                    b["lineage"]=dict(partition="TRAIN",family=b["tool"]["name"],source_group=group,
                        source=source,subtype=k,pair_id=group if len(variants)==2 else None,
                        template_id=f"TRAIN/{domain}/{source}/{k}",parent_ids=[])
                groups.append(variants)
        rng.shuffle(groups)
        flat=[b for g in groups for b in g]
        for i in range(0,len(flat),40):
            yield flat[i:i+40]


def main(dest):
    plan=load(ROOT/"data/TOOLOPEX_V2/v1/contracts/SPLIT_PLAN.json")["synthetic"]
    packs=list(plans(plan))
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    assert sum(map(len,packs))==400 and all(len(p)==40 for p in packs)
    assert len({b["id"] for p in packs for b in p})==400
    check=Counter()
    files={}
    for i,pack in enumerate(packs):
        batch=f"pack{i+1:02d}"
        views=[]
        for b in pack:
            b["lineage"]["batch"]=batch
            v=writing_packet(b)
            assert set(v)=={"id","tool","scenario","sources","style","intent"}
            review=review_packet(b,"fixture")
            assert set(review)=={"id","tool","query"}
            example,operations,audit=compile_example(b,"fixture")
            p=codec.prompt(b["tool"],"fixture")
            ids=codec.answer(example["arguments"])
            trace=codec.trajectory(p,ids)
            assert score(serialize(example["arguments"]),example["arguments"],p.spec)["correct"]
            covered={r[0] for r in trace}
            assert set(operations["fields"])<=covered,(b["id"],trace)
            check.update([b["lineage"]["source"]])
            views.append(v)
        for key,rows in [("private",pack),("writing",views)]:
            path=dest/key/(batch+".jsonl")
            save(path,rows,lines=True)
            files[path.relative_to(dest).as_posix()]=digest(path)
    save(dest/"PILOT_PLAN.json",dict(rows=check,files=files,seed=20261213,
         groups=len({b["lineage"]["source_group"] for p in packs for b in p})))
    print(check)

if __name__=="__main__":
    main(Path(sys.argv[1]))
