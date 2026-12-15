"""P7 training-path qualification on the registered schedule, with no candidate selection."""
import argparse
import gc
import os
from pathlib import Path
import random
import time

import torch
from transformers import LlamaForCausalLM
from .io import load,save,digest,fingerprint
from .baseline import standard,reload_standard
from .training import Engine,collate,hash_state,export
from .material import dataset,calendar,stream
from .encoding import Codec
from .schema import score
from .io import rows


def device_setup(seed,cap):
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    assert torch.cuda.device_count()==1
    gpu=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction((cap*2**20)/gpu.total_memory,device=0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    random.seed(seed)
    torch.manual_seed(seed)
    return gpu


def raw_model(path):
    return LlamaForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,
        attn_implementation="sdpa").to("cuda")


def fresh(args):
    model=standard(raw_model(args.model),stream(args.seed,"qv"))
    return model


def add_blocks(model,arm,seed):
    if arm=="B0":return []
    from .routing import attach
    return attach(model,arm,seed)


def measure():
    return dict(reserved=torch.cuda.max_memory_reserved()/2**20,allocated=torch.cuda.max_memory_allocated()/2**20)


def ready(args,engine,gpu,opened):
    params=engine.params
    assert {id(p) for g in engine.optimizer.param_groups for p in g["params"]}=={id(p) for p in params.values()}
    qv={k:v for k,v in params.items() if ".lora_" in k}
    temp=Path(args.out)/".LOADED.pending"
    save(temp,dict(arm=args.arm,device=os.environ["CUDA_VISIBLE_DEVICES"],
        visible=1,uuid=str(gpu.uuid),gpu=gpu.name,trainable=sum(v.numel() for v in params.values()),
        layers=len(engine.blocks),names=list(params),initial_qv=hash_state(qv),initial_all=hash_state(params),
        parameters_by_part={p:sum(v.numel() for k,v in params.items() if engine.parts[k]==p)
            for p in set(engine.parts.values())},opened=opened,precision="fp32",memory=measure(),
        torch=torch.__version__,checkpoint=engine.checkpoint,partial_head=engine.partial_head,
        deterministic=torch.are_deterministic_algorithms_enabled(),memory_cap=args.cap))
    temp.rename(Path(args.out)/"LOADED.json")


@torch.no_grad()
def plain(model,example):
    b=collate([example],model.device)
    model.eval()
    return model(input_ids=b.inputs,attention_mask=b.mask,position_ids=b.positions,use_cache=False,
                 logits_to_keep=len(example.answer)).logits


@torch.no_grad()
def predict(engine,example):
    engine.model.eval()
    with engine.compute(collate([example],engine.device)) as (logits,ctx):
        return logits


def run(args):
    gpu=device_setup(args.seed,args.cap)
    folder=Path(args.out)
    material=Path(args.data)/"train"
    assert digest(material/"MANIFEST.json")==args.manifest
    samples,targets,opened=dataset(material,args.arm,args.recipe)
    order=calendar(samples,args.seed)
    orders=load(material/"MANIFEST.json")["orders"][args.recipe][str(args.seed)]
    assert fingerprint([[samples[i].uid for i in batch] for batch in order])==orders["order_sha"]
    contract=dict(manifest=args.manifest,opened=opened,order=orders["order_sha"],seed=args.seed,width=args.width)
    model=fresh(args)
    specimen=samples[order[1][2]]
    base=plain(model,specimen)
    blocks=add_blocks(model,args.arm,args.seed)
    engine=Engine(model,blocks,args.arm,args.seed,len(order),args.lr,checkpoint=True)
    assert engine.partial_head
    ready(args,engine,gpu,opened)
    diff=float((base-predict(engine,specimen)).abs().max())
    save(folder/"INIT.json",dict(specimen=specimen.uid,maxdiff=diff,contract=contract))
    assert diff==0
    del base
    initial=folder/"initial.pt"
    saved=folder/"step2.pt"
    digests={"initial":engine.save(initial,contract)}
    torch.cuda.empty_cache()
    history=[]
    def step(i,kind,audit=True):
        batch=[samples[j] for j in order[i]]
        torch.cuda.synchronize()
        start=time.perf_counter()
        record=engine.accumulate(batch,targets,width=args.width,audit=audit)
        torch.cuda.synchronize()
        duration=time.perf_counter()-start
        save(folder/f"{kind}_{i}.json",dict(record=record,seconds=duration,memory=measure()))
        return record
    history=[step(0,"continuous"),step(1,"continuous")]
    digests["step2"]=engine.save(saved,contract)
    history.append(step(2,"continuous"))
    # Reload with a fresh optimizer and new trainable parameters. Raw tensors stay frozen.
    engine.restore(initial,contract)
    for i in range(2):
        result=step(i,"repeat")
        assert history[i]==result,("repeat",i,[k for k in result if result[k]!=history[i][k]])
    del engine
    gc.collect()
    engine=Engine(model,blocks,args.arm,args.seed,len(order),args.lr,checkpoint=False)
    engine.checkpoint=True  # model already has gradient checkpointing enabled
    engine.restore(saved,contract)
    result=step(2,"resume")
    assert history[2]==result,("resume",[k for k in result if result[k]!=history[2][k]])
    save(folder/"REPLAY.json",dict(passed=True,checkpoints=digests,compared=list(result)))
    probes={"longest":lambda s:s.length,"answer":lambda s:len(s.answer)}
    for kind,metric in probes.items():
        i=max(range(len(order)),key=lambda j:max(metric(samples[t]) for t in order[j]))
        step(i,kind,False)
    reference=predict(engine,specimen)
    hashes=export(engine,folder/"weights")
    save(folder/"EXPORT.json",hashes)
    del engine,model,blocks
    gc.collect()
    torch.cuda.empty_cache()
    model=reload_standard(raw_model(args.model),folder/"weights/adapter")
    blocks=add_blocks(model,args.arm,args.seed)
    if blocks:
        extra=torch.load(folder/"weights/extra.pt",map_location="cpu",weights_only=True)
        names={n:p for n,p in model.named_parameters() if p.requires_grad}
        assert set(names)==set(extra)
        with torch.no_grad():
            for n,p in names.items():p.copy_(extra[n])
    model.eval()
    with torch.no_grad():
        if blocks:
            from .routing import forward,Routing
            from .training import route_coordinates
            batch=collate([specimen],model.device)
            ctx=Routing(route_coordinates(batch))
            current=forward(model,blocks,ctx,input_ids=batch.inputs,attention_mask=batch.mask,
                position_ids=batch.positions,use_cache=False,logits_to_keep=len(specimen.answer)).logits
        else:current=plain(model,specimen)
    peak=float((current-reference).abs().max())
    save(folder/"RELOAD.json",dict(peak=peak,memory=measure(),same=torch.equal(current,reference)))
    assert peak==0.,peak
    from .generate import generate
    codec=Codec(args.model)
    samples_eval=[]
    for category in ("native","synthetic"):
        row=next(rows(Path(args.data)/"calib"/(category+".examples.jsonl")))
        prompt=codec.prompt(row["tool"],row["query"])
        for strict in (True,False):
            pred=generate(model,blocks,codec,prompt,constrained=strict,details=True)
            grade=score(pred["raw"],row["arguments"],prompt.spec,capped=pred["finish"]!="eos")
            samples_eval.append(dict(id=row["id"],category=category,constrained=strict,
                prompt=prompt.text,inputs=prompt.ids,gold=row["arguments"],pred=pred,score=grade))
    save(folder/"CALIB_DEMO.json",samples_eval)
    save(folder/"DONE.json",dict(steps=5,demo=len(samples_eval),memory=measure()))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    for key in ("out","model","arm","data","manifest"):a.add_argument("--"+key,required=True)
    a.add_argument("--recipe",default="Augmented")
    a.add_argument("--width",type=int,default=1)
    a.add_argument("--lr",type=float,default=1e-4)
    a.add_argument("--seed",type=int,default=20261213)
    a.add_argument("--cap",type=int,default=18432)
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.MATH):run(a.parse_args())
