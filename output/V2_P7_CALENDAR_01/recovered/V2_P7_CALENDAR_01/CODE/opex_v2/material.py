"""Frozen TRAIN token files. Labels are separate from all inputs, including H's permutation."""
from dataclasses import dataclass
from pathlib import Path
import math
import random
from .io import rows,load,digest,fingerprint

SUPERVISED=frozenset({"E","B1_Aux","H"})
ARMS=frozenset({"B0","B1","B2","E","I","R","H","B1_Aux"})


def stream(seed,key):
    return int(fingerprint([seed,key])[:8],16)


@dataclass
class Sample:
    uid: str
    prompt: list
    answer: list
    spans: dict | None=None
    routes: list | None=None

    @property
    def length(self):return len(self.prompt)+len(self.answer)-1


def dataset(folder,arm,recipe):
    if arm not in ARMS or recipe not in ("Natural","Augmented"):raise ValueError("unregistered condition")
    base=Path(folder)
    manifest=load(base/"MANIFEST.json")
    opened={}
    def read(name):
        file=base/name
        h=digest(file)
        assert manifest["files"][name]==h
        opened[name]=h
        return list(rows(file))
    samples=[]
    targets={} if arm in SUPERVISED else None
    for part in (["native","synthetic"] if recipe=="Augmented" else ["native"]):
        text=read(part+".tokens.jsonl")
        batch=[Sample(r["id"],r["prompt"],r["answer"]) for r in text]
        if arm!="B0":
            info=read(part+".routes.jsonl")
            for r,x in zip(info,batch,strict=True):
                assert r["id"]==x.uid and len(r["routes"])==len(x.answer)
                x.spans,x.routes=r["spans"],r["routes"]
        if targets is not None:
            label="permuted" if arm=="H" else "trusted"
            sup=read(part+"."+label+"."+recipe+".jsonl" if arm=="H" else part+".trusted.jsonl")
            for r,x in zip(sup,batch,strict=True):
                assert r["id"]==x.uid
                targets[x.uid]=r["fields"]
        samples.extend(batch)
    assert len({x.uid for x in samples})==len(samples)
    return samples,targets,opened


def calendar(samples,seed,epochs=2,size=8):
    """Fixed batch order. Local length buckets, shuffled batches, no omitted rows."""
    rng=random.Random(stream(seed,"shuffle"))
    n=len(samples)
    result=[]
    for epoch in range(epochs):
        perm=list(range(n))
        rng.shuffle(perm)
        remainder=n%size
        stop=n-remainder
        groups=[]
        width=size*32
        for lo in range(0,stop,width):
            pool=perm[lo:min(stop,lo+width)]
            pool.sort(key=lambda i:samples[i].length)
            groups.extend(pool[j:j+size] for j in range(0,len(pool),size))
        rng.shuffle(groups)
        if remainder:groups.append(perm[stop:])
        assert sorted(i for g in groups for i in g)==list(range(n))
        result.extend(groups)
    return result


def rate(step,total,peak):
    """One-indexed updates. Warm up linearly then decay smoothly to zero."""
    if not 1<=step<=total:raise ValueError("step out of range")
    warm=max(1,math.ceil(.05*total))
    if step<=warm:return peak*step/warm
    return peak*.5*(1+math.cos(math.pi*(step-warm)/(total-warm)))
