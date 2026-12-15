"""Training-only replacement for an accidental equality missed beside punctuation."""
from produce_train import *
import produce_train as driver


def replace_equalities():
    rejected=[]
    def safe(*args,**kwargs):
        for group,items in groupby(generate(*args,**kwargs),key=lambda b:b["lineage"]["source_group"]):
            pack=list(items)
            keys=set()
            for b in pack:
                for k,part in enumerate(b["origins"]):
                    if part["kind"] in ("diff","refund"):
                        x,y=f"s{k}_x",f"s{k}_y"
                        if b["sources"][x]==2*b["sources"][y]:keys.add(x)
            if keys:
                rejected.append(dict(group=group,reason="difference equals operand",original=deepcopy(pack)))
                for b in pack:
                    for key in keys:b["sources"][key]+=1
                    b["lineage"]["resampled"]=sorted(keys)
            yield from pack
    driver.generate=safe
    return rejected


if __name__=="__main__":
    rejected=replace_equalities()
    dest=BASE/"train_candidate_01"
    stage(dest,False)
    save(dest/"REJECTED.jsonl",rejected,lines=True)
    save(dest/"REPLACEMENT.json",dict(script=digest(__file__),rejected=digest(dest/"REJECTED.jsonl"),
        plan=digest(dest/"PLAN.json"),groups=len(rejected)))
