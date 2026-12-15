"""P7 TRAIN-only memorization check plus constrained and free decoding replay."""
import argparse
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from .short_run import device_setup,ready,fresh,add_blocks,measure
from .training import Engine,collate,losses,hash_state
from .io import save,digest,load
from .material import dataset,calendar,Sample
from .probe import TOOL,QUERY,GOLD,NESTED_TOOL,NESTED_QUERY,NESTED_GOLD,differences
from .encoding import Codec
from .generate import generate,greedy
from .prefix import Prefix
from .batch_generate import decode
from .schema import score,parse,equal


def reload_smoke(engine,folder):
    arm=engine.arm
    sha={"E":"458fd5eb8265a5d2835a07930e815227e85393bd98bb6b8753080c6871b0f294",
         "B0":"28242da2fbeb25aa21b54621ab887d7f8a44a5f77cd6dcc669908d1343a61761"}
    root=folder/("V2_P7_SMOKE_01" if arm=="E" else "V2_P7_SMOKE_02")/arm
    w=root/"weights"
    f=w/"adapter/adapter_model.safetensors"
    assert digest(f)==sha[arm]
    adapter=load_file(str(f))
    info=set_peft_model_state_dict(engine.model,adapter)
    assert not info.unexpected_keys
    for k,v in engine.params.items():
        if "lora_" in k:assert torch.equal(adapter[k.replace(".default.","." )],v.cpu())
    if arm=="E":
        assert digest(w/"extra.pt")=="e155b757108f4971b2176804431130e35adfb7474dbcf2da31ea32dc36122321"
        extra=torch.load(w/"extra.pt",weights_only=True,map_location="cpu")
        assert set(extra)=={k for k in engine.params if "lora_" not in k}
        with torch.no_grad():
            for k,v in extra.items():engine.params[k].copy_(v)


@torch.no_grad()
def check(engine,codec,out,constrained):
    model,blocks=engine.model.eval(),engine.blocks
    group=[(TOOL,QUERY,GOLD),(NESTED_TOOL,NESTED_QUERY,NESTED_GOLD)]
    prompts=[codec.prompt(t,q) for t,q,g in group]
    # Eight active slots, both short and long prompts. Uneven completion.
    pairs=[[],[]]
    def observe(t,live,logits,routes,ctx):
        for i in (0,1):
            if i in live:pairs[i].append(logits[i].cpu())
    pred,timing=decode(model,blocks,codec,prompts*4,constrained=constrained,
                       details=[0,1],observer=observe if constrained else None)
    save(out/f"BATCH_{constrained}.json",dict(timing=timing,pred=pred,peak=measure()))
    results=[]
    for i,prompt in enumerate(prompts):
        x=pred[i]
        ref=generate(model,blocks,codec,prompt,constrained=constrained,details=True)
        gold=group[i][2]
        grade=score(x["raw"],gold,prompt.spec,capped=x["finish"]!="eos")
        fields={}
        if grade["json"]:
            obj=parse(x["raw"])
            fields={k:k in obj and equal(obj.get(k),v,prompt.spec["properties"][k]) for k,v in gold.items()}
        item=dict(input=prompt.ids,text=prompt.text,spans=prompt.spans,reference=gold,
            scalar=ref,score=grade,fields=fields,comparisons=[])
        same=all(x[k]==z[k] for z in [ref,*pred[i::2]] for k in ("ids","finish","raw"))
        item["same"]=same
        if constrained and x["finish"]=="eos":
            trace=codec.trajectory(prompt,x["ids"])
            sample=Sample("probe",prompt.ids,x["ids"],prompt.spans,trace)
            with engine.compute(collate([sample],model.device)) as (teacher,ctx):
                parser=Prefix(prompt.spec)
                index=0
                for j,(actual,step) in enumerate(zip(pairs[i],x["trace"],strict=True)):
                    d=differences(teacher[0,j],actual.to(model.device))
                    token,parser,rank=greedy(teacher[0,j],parser,codec,True)
                    d.update(teacher=token,match=token==step["selected"],rank=rank,
                             choice=True,gate=0.)
                    assert step["state"]==trace[j][2] and step["path"]==trace[j][0]
                    if blocks and trace[j][0] is not None:
                        for l,v in ctx.record.items():
                            d["choice"] &= step["chosen"][str(l)]==v["chosen"][index].tolist()
                            d["gate"]=max(d["gate"],max(abs(a-b) for a,b in
                                zip(step["gates"][str(l)],v["gates"][index].tolist())))
                        index+=1
                    item["comparisons"].append(d)
        results.append(item)
    save(out/f"COMPARE_{constrained}.json",results)
    assert all(z["same"] for z in results)
    if constrained:
        assert all(z["comparisons"] for z in results)
        assert all(d["match"] and d["choice"] and d["same_argmax"] and d["rel_rms"]<.03
            for z in results for d in z["comparisons"])


def run(args):
    out=Path(args.out)
    gpu=device_setup(args.seed,args.cap)
    folder=Path(args.data)/"train"
    assert digest(folder/"MANIFEST.json")==args.manifest
    data,targets,opened=dataset(folder,args.arm,"Augmented")
    order=calendar(data,args.seed)
    model=fresh(args)
    engine=Engine(model,add_blocks(model,args.arm,args.seed),args.arm,args.seed,10,.0001,checkpoint=True)
    ready(args,engine,gpu,opened)
    fixed=[data[i] for i in order[0]]
    frozen=lambda:hash_state({k:v for k,v in model.named_parameters() if not v.requires_grad})
    pre=frozen()
    history=[]
    for i in range(10):
        r=engine.accumulate(fixed,targets,width=8)
        history.append(r)
    model.eval()
    batch=collate(fixed,engine.device)
    with torch.no_grad(),engine.compute(batch) as (scores,ctx):
        end=float(losses(scores,batch.target))
    del scores,ctx
    assert pre==frozen()
    save(out/"MEMORIZE.json",dict(history=history,final=end,frozen=pre,peak=measure()))
    engine.optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    reload_smoke(engine,Path(args.data).parent/"runs")
    codec=Codec(args.model)
    for strict in (True,False):check(engine,codec,out,strict)
    save(out/"DONE.json",dict(memory=measure(),weights=hash_state(engine.params)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("model","arm","out","data","manifest"):p.add_argument("--"+field,required=True)
    p.add_argument("--seed",type=int,default=20261213)
    p.add_argument("--cap",type=int,required=True)
    p.add_argument("--width",type=int)
    with sdpa_kernel(SDPBackend.MATH):run(p.parse_args())
