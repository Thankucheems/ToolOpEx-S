"""P7 exercise production partitions, including boundary examples across seeds."""
import argparse
from collections import Counter
from pathlib import Path
import time
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from .io import digest,save,load,fingerprint
from .material import dataset,calendar
from .schedule import width,shape
from .short_run import device_setup,ready,fresh,add_blocks,measure
from .training import Engine


def run(args):
    gpu=device_setup(args.seed,args.cap)
    out=Path(args.out)
    folder=Path(args.data)/"train"
    assert digest(folder/"MANIFEST.json")==args.manifest
    data,targets,opened=dataset(folder,args.arm,"Augmented")
    order=calendar(data,args.seed)
    model=fresh(args)
    engine=Engine(model,add_blocks(model,args.arm,args.seed),args.arm,args.seed,len(order),1e-4,checkpoint=True)
    ready(args,engine,gpu,opened)
    contract=dict(seed=args.seed,manifest=args.manifest,opened=opened)
    cases={}
    census={}
    for recipe in ("Augmented","Natural"):
        items=data if recipe=="Augmented" else data[:16225]
        for seed in range(20261213,20261218):
            counts=Counter()
            groups=calendar(items,seed)
            entry=load(folder/"MANIFEST.json")["orders"][recipe][str(seed)]
            assert fingerprint([[items[i].uid for i in g] for g in groups])==entry["order_sha"]
            for group in groups:
                batch=[items[i] for i in group]
                w=width(batch)
                counts[w]+=1
                if len(group)!=8:continue
                length,a=shape(batch)
                for label,value in [("mixed",length+a),("length",length),("answer",a)]:
                    key=f"{w}_{label}"
                    if key not in cases or value>cases[key][0]:cases[key]=value,batch
            census[f"{recipe}_{seed}"]=counts
    save(out/"CENSUS.json",census)
    def train(batch,kind,audit=False):
        w=width(batch)
        torch.cuda.synchronize()
        t=time.perf_counter()
        r=engine.accumulate(batch,targets,width=w,audit=audit)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        save(out/f"{kind}.json",dict(record=r,seconds=elapsed,peak=measure(),width=w,shape=shape(batch)))
        return r
    batches=[[data[i] for i in group] for group in order[:3]]
    p=out/"restart.pt"
    engine.save(p,contract)
    ref=[train(b,f"reference_{i}",True) for i,b in enumerate(batches)]
    engine.restore(p,contract)
    for i,b in enumerate(batches):assert train(b,f"replay_{i}",True)==ref[i]
    seen=set()
    for key,(_,batch) in sorted(cases.items(),reverse=True):
        ids=tuple(s.uid for s in batch)
        if ids in seen:continue
        seen.add(ids)
        train(batch,"edge_"+key)
    save(out/"DONE.json",dict(peak=measure(),checked=len(seen),replay=3))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("model","arm","out","data","manifest"):p.add_argument("--"+field,required=True)
    p.add_argument("--seed",type=int,default=20261213)
    p.add_argument("--cap",type=int,required=True)
    p.add_argument("--width",type=int)
    with sdpa_kernel(SDPBackend.MATH):run(p.parse_args())
