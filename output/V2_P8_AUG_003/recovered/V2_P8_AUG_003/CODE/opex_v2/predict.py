"""Deterministic prediction files with immutable inputs and no panel identifiers in the model path."""
from pathlib import Path
import time
from .batch_generate import decode
from .io import digest,rows,save,canonical,fingerprint
from .material import stream
from .schema import score
from .short_run import measure


def partition(prompts):
    # Group on visible lengths only. Long prompts get smaller prefill batches.
    order=sorted(range(len(prompts)),key=lambda i:(len(prompts[i].ids),i))
    batch=[]
    for i in order:
        n=len(prompts[i].ids)
        if batch and (len(batch)>=8 or (len(batch)+1)*n>4608):
            yield batch
            batch=[]
        batch.append(i)
    if batch:yield batch


def evaluate(folder,path,sha,codec,model,blocks,seed,*,constrained=True,intervention=None):
    assert digest(path)==sha
    folder=Path(folder)
    folder.mkdir()
    start=time.perf_counter()
    cases=list(rows(path))
    assert cases and len({r["id"] for r in cases})==len(cases)
    prompts=[codec.prompt(r["tool"],r["query"]) for r in cases]
    model.eval()
    batches=[]
    total=0
    with (folder/"predictions.jsonl").open("x",encoding="utf8") as writer:
        for j,indices in enumerate(partition(prompts)):
            sample=[prompts[i] for i in indices]
            ids=[cases[i]["id"] for i in indices]
            rng=[stream(seed,["random_route","evaluation",uid]) for uid in ids]
            details=[k for k,i in enumerate(indices) if i==0 or int(fingerprint(cases[i]["id"])[:6],16)%100==0]
            predictions,stats=decode(model,blocks,codec,sample,constrained=constrained,seeds=rng,
                details=details,intervention=intervention)
            batches.append(dict(batch=j,ids=ids,**stats))
            for k,(i,pred) in enumerate(zip(indices,predictions,strict=True)):
                r=cases[i]
                obj=dict(id=r["id"],batch=j,prompt_tokens=len(prompts[i].ids),
                    prompt_sha=fingerprint(prompts[i].ids),warnings=prompts[i].warnings,
                    seed=rng[k],prediction=pred)
                if k in details:obj.update(prompt=prompts[i].text,inputs=prompts[i].ids,spans=prompts[i].spans)
                if "arguments" in r:
                    obj["metrics"]=score(pred["raw"],r["arguments"],prompts[i].spec,capped=pred["finish"]!="eos")
                writer.write(canonical(obj)+"\n")
                total+=1
            writer.flush()
    assert total==len(cases)
    stats=dict(seconds=time.perf_counter()-start,n=total,input_sha=sha,constrained=constrained,
        predictions_sha=digest(folder/"predictions.jsonl"),peak=measure(),batches=batches)
    save(folder/"REPORT.json",stats)
    return digest(folder/"REPORT.json")
