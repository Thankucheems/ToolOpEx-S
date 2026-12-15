"""P7 tokenization, training-only shuffling of trusted sets, strict release whitelist."""
from collections import defaultdict,Counter
from pathlib import Path
import random
import sys

from training_corpus import ROOT,BASE,write_ordered
from opex_v2.encoding import Codec
from opex_v2.io import load,rows,digest,fingerprint,save
from opex_v2.material import calendar,Sample

DEST=BASE/"training_v1"
OUT=ROOT/"output/V2_P7_DATA_01"
POOLS={"native":BASE/"natural_v2/TRAIN","synthetic":BASE/"synthetic/TRAIN"}


def check_sources():
    manifest={}
    for part,folder in POOLS.items():
        h=folder/"MANIFEST.json" if part=="synthetic" else folder.parent/"MANIFEST.json"
        items=load(h)["files"]
        for name in ("examples","lineage","operations"):
            file=folder/(name+".jsonl")
            sha=digest(file)
            assert sha==items[("TRAIN/" if part=="native" else "")+name]
            manifest[file.relative_to(ROOT).as_posix()]=sha
    return manifest


def permute(targets,groups):
    """Rotate by largest group width within cardinality strata. No self-group donors."""
    by_k=defaultdict(lambda:defaultdict(list))
    for uid,fields in targets.items():
        for path,labs in fields.items():by_k[len(labs)][groups[uid]].append((uid,path,labs))
    out={uid:{} for uid in targets}
    summary={}
    for k,bins in by_k.items():
        rng=random.Random(int(fingerprint(["H.semantic",20261213,k])[:12],16))
        names=sorted(bins)
        rng.shuffle(names)
        pool=[]
        for name in names:
            b=bins[name]
            rng.shuffle(b)
            pool.extend(b)
        offset=max(map(len,bins.values()))
        assert 2*offset<=len(pool),(k,offset,len(pool))
        offset=rng.randint(offset,len(pool)-offset)
        different=0
        for (uid,path,labs),(donor,_,alt) in zip(pool,pool[offset:]+pool[:offset]):
            assert groups[uid]!=groups[donor] and len(labs)==len(alt)==k
            out[uid][path]=alt
            different+=int(labs!=alt)
        summary[k]=dict(total=len(pool),changed=different,groups=len(names),offset=offset)
    assert all(set(targets[key])==set(out[key]) for key in targets)
    assert Counter(tuple(x) for y in targets.values() for x in y.values())==Counter(
        tuple(x) for y in out.values() for x in y.values())
    return out,summary


def build():
    sources=check_sources()
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    stats=defaultdict(Counter)
    files={}
    group={}
    labels={}
    samples={}
    def put(name,records):
        path=DEST/(name+".jsonl")
        write_ordered(path,records)
        files[path.name]=digest(path)
    for part,folder in POOLS.items():
        encoded=[]
        routes=[]
        targets=[]
        samples[part]=[]
        for r,t,l in zip(*(rows(folder/(key+".jsonl")) for key in ("examples","operations","lineage")),strict=True):
            uid=r["id"]
            assert set(r)=={"id","tool","query","arguments"} and uid==t["id"]==l["id"] and uid not in group
            group[uid]=l["source_group"]
            prompt=codec.prompt(r["tool"],r["query"])
            answer=codec.answer(r["arguments"])
            trace=codec.trajectory(prompt,answer)
            assert len(answer)<=512 and len(prompt.ids)+len(answer)<=4096
            active={p for p,k,v in trace if p is not None}
            valid={}
            counts=stats[part]
            for p,f in t["fields"].items():
                if f["confidence"]!="A" or not f["active"] or not f["labels"]:
                    counts["unknown"]+=1
                    continue
                if p not in active:
                    counts["no_site"]+=1
                    continue
                idx=sorted(int(x[1:])-1 for x in f["labels"])
                assert idx and set(idx)<=set(range(4))
                valid[p]=idx
                counts["active"]+=1
            labels[uid]=valid
            counts.update(dict(rows=1,prompt=len(prompt.ids),answer=len(answer),sites=sum(x[0]!=None for x in trace),
                               rows_labeled=bool(valid),rows_no_site=not active))
            samples[part].append(Sample(uid,prompt.ids,answer))
            encoded.append(dict(id=uid,prompt=prompt.ids,answer=answer))
            routes.append(dict(id=uid,spans=prompt.spans,routes=trace))
            targets.append(dict(id=uid,fields=valid))
        put(part+".tokens",encoded)
        put(part+".routes",routes)
        put(part+".trusted",targets)
    order={}
    shuffled={}
    for recipe,parts in (("Natural",["native"]),("Augmented",["native","synthetic"])):
        values=[x for part in parts for x in samples[part]]
        assert len(values)==(16225 if recipe=="Natural" else 32225)
        ht,shuffled[recipe]=permute({x.uid:labels[x.uid] for x in values},group)
        for part in parts:
            put(part+".permuted."+recipe,(dict(id=x.uid,fields=ht[x.uid]) for x in samples[part]))
        orders={}
        for seed in range(20261213,20261218):
            batches=calendar(values,seed)
            ids=[[values[i].uid for i in g] for g in batches]
            stats_len=[max(len(values[i].prompt) for i in g)+max(len(values[i].answer) for i in g)-1 for g in batches]
            orders[seed]=dict(updates=len(ids),order_sha=fingerprint(ids),max_padded=max(stats_len),
                padded_tokens=sum(len(g)*m for g,m in zip(batches,stats_len)))
        order[recipe]=orders
    # Manifest contains hashes only; no label targets or statistics shared with the blind arms.
    save(DEST/"MANIFEST.json",dict(files=files,orders=order))
    save(OUT/"DATA_AUDIT.json",dict(sources=sources,stats=stats,permutation=shuffled,orders=order,
        manifest=digest(DEST/"MANIFEST.json"),script=digest(__file__),
        code={p.name:digest(p) for p in (ROOT/"repo/opex_v2").glob("*.py") if p.stem in
              ("material","io","encoding","schema","prefix")}))
    print(dict(stats),shuffled)
    for name,o in order.items():print(name,o[20261213])


if __name__=="__main__":build()
