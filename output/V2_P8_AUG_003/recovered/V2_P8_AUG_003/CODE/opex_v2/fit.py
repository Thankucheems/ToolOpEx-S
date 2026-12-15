"""Phase one, original-base candidates only. No selection or access to held-out panels."""
import argparse
import json
import os
from pathlib import Path
import time
import importlib.metadata
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from .io import load,save,digest,fingerprint,canonical
from .short_run import device_setup,ready,fresh,add_blocks,measure
from .training import Engine,hash_state,export
from .material import dataset,calendar,ARMS
from .schedule import width
from .durable import journal,recover
from .encoding import Codec
from .predict import evaluate


def run(args):
    start=time.perf_counter()
    out=Path(args.out)
    plan=load(out.parent/"PLAN.json")
    spec=plan["registration"]
    assert fingerprint(spec)==args.registration
    assert args.arm in ARMS and args.lr in spec["lr"] and args.seed in spec["seeds"]
    assert args.recipe==spec["recipe"]
    assert args.arm in spec["arms"]
    gpu=device_setup(args.seed,args.cap)
    # The supervisor checks the minimum common to both slots. Check a
    # larger per-worker requirement before allocating model tensors.
    if args.cap+3072>plan["minimum_free_mib"]:
        import subprocess
        free=int(subprocess.check_output(["nvidia-smi","--id="+os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
        if free<args.cap+3072:raise RuntimeError(f"insufficient free memory: {free} MiB")
    for k,h in spec["model_files"].items():assert digest(Path(args.model)/k)==h
    for k,v in spec["packages"].items():assert importlib.metadata.version(k).split("+")[0]==v
    root=Path(args.data)
    material=root/"train"
    assert digest(material/"MANIFEST.json")==spec["manifest"]
    data,targets,opened=dataset(material,args.arm,args.recipe)
    order=calendar(data,args.seed)
    order_sha=fingerprint([[data[i].uid for i in group] for group in order])
    partition_sha=fingerprint([width([data[i] for i in group]) for group in order])
    registered=load(material/"MANIFEST.json")["orders"][args.recipe][str(args.seed)]
    assert registered["order_sha"]==order_sha and registered["updates"]==len(order)
    contract=dict(arm=args.arm,seed=args.seed,recipe=args.recipe,peak=args.lr,order=order_sha,
        micro=partition_sha,opened=opened,steps=len(order),manifest=spec["manifest"],
        freeze=spec["freeze"],base=spec["model_files"],runtime=str(torch.__version__),
        hardware=gpu.name,packages=spec["packages"],precision="FP32 math SDPA",
        implementation=spec["core"])
    save(out/"CONTRACT.json",contract)
    model=fresh(args)
    blocks=add_blocks(model,args.arm,args.seed)
    engine=Engine(model,blocks,args.arm,args.seed,len(order),args.lr,checkpoint=True)
    assert engine.partial_head
    ready(args,engine,gpu,opened)
    previous=None
    if args.resume:
        source=Path(args.resume)
        assert source.resolve().is_relative_to(root.parent/"runs")
        assert load(source.parent/"EXIT.json")["exit_code"]!=0
        previous=dict(source=args.resume,digest=args.resume_sha,
            receipt=recover(engine,source,args.resume_sha,contract))
    save(out/"BEGIN.json",dict(start_step=engine.index,prior=previous,init_seconds=time.perf_counter()-start,
        trainable=hash_state(engine.params),disk_free=os.statvfs(out).f_bavail*os.statvfs(out).f_frsize))
    train_start=time.perf_counter()
    last=None
    with (out/"updates.jsonl").open("xb") as log:
        for i in range(engine.index,len(order)):
            batch=[data[j] for j in order[i]]
            w=width(batch)
            t=time.perf_counter()
            step=engine.accumulate(batch,targets,width=w)
            assert step["step"]==i+1
            step.update(width=w,seconds=time.perf_counter()-t)
            log.write((canonical(step)+"\n").encode())
            if i<3 or (i+1)%25==0:log.flush()
            if i==2 or (i+1)%200==0 or (i+1)%(len(order)//2)==0:
                last=journal(engine,out,contract,log)
        if last is None:last=journal(engine,out,contract,log)
    assert last["step"]==len(order)==engine.index
    duration=time.perf_counter()-train_start
    weights=export(engine,out/"weights")
    save(out/"TRAINED.json",dict(seconds=duration,peak=measure(),weights=weights,step=engine.index,
        final=hash_state(engine.params),checkpoint=last))
    engine.optimizer.zero_grad(set_to_none=True)
    del engine
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    codec=Codec(args.model)
    reports={}
    for part,sha in spec["calib"].items():
        assert part in ("native","synthetic")
        path=root/"calib"/(part+".examples.jsonl")
        reports[part]=evaluate(out/part,path,sha,codec,model,blocks,args.seed)
    save(out/"DONE.json",dict(seconds=time.perf_counter()-start,reports=reports,weights=weights,
        trained=digest(out/"TRAINED.json"),calib_peak=measure()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("out","model","data","arm","recipe","registration"):p.add_argument("--"+key,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--cap",type=int,required=True)
    p.add_argument("--lr",type=float,required=True)
    p.add_argument("--resume")
    p.add_argument("--resume-sha")
    with sdpa_kernel(SDPBackend.MATH):run(p.parse_args())
