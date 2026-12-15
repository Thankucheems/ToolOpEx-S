"""Benchmarks on natural and synthetic TRAIN batches. No selection on task scores."""
import argparse
import time
import torch
from pathlib import Path
from torch.nn.attention import sdpa_kernel,SDPBackend
from .material import dataset,calendar
from .training import Engine
from .short_run import device_setup,ready,fresh,add_blocks,measure
from .io import digest,save,load


def profile(args):
    directory=Path(args.out)
    gpu=device_setup(args.seed,args.cap)
    folder=Path(args.data)/"train"
    assert digest(folder/"MANIFEST.json")==args.manifest
    data,targets,opened=dataset(folder,args.arm,"Augmented")
    order=calendar(data,args.seed)
    model=fresh(args)
    blocks=add_blocks(model,args.arm,args.seed)
    engine=Engine(model,blocks,args.arm,args.seed,len(order),.0001,checkpoint=True)
    ready(args,engine,gpu,opened)
    def stats(index):
        batch=[data[i] for i in order[index]]
        return max(len(s.prompt) for s in batch)+max(len(s.answer) for s in batch)-1,max(len(s.answer) for s in batch)
    census=[stats(i) for i in range(len(order))]
    # Short, medium and long, including the upper end within each packing band.
    upper=max((i for i,(p,a) in enumerate(census) if p<=630 and a<=85),key=lambda i:sum(census[i]))
    longest=max(range(len(census)),key=lambda i:census[i][0])
    widest=max(range(len(census)),key=lambda i:census[i][1])
    history=[]
    for i,w in [(0,8),(1,8),(2,1),(2,4),(2,8),(2,8),(upper,8),(upper,8),(longest,1),(widest,1)]:
        b=[data[t] for t in order[i]]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        record=engine.accumulate(b,targets,width=w)
        torch.cuda.synchronize()
        dt=time.perf_counter()-t
        stats_row=dict(batch=i,step=engine.index,width=w,pad=census[i],elapsed=dt,peak=measure(),
            tokens=record["prompt_tokens"]+record["answer_tokens"],ce=record["ce"],norm=record["grad_norm"])
        save(directory/f"PROFILE_{engine.index:02}.json",stats_row)
        history.append(stats_row)
    save(directory/"DONE.json",dict(hist=history,full=sum(p<=630 and a<=85 for p,a in census),total=len(census)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("model","arm","out","data","manifest"):p.add_argument("--"+field,required=True)
    p.add_argument("--seed",type=int,default=20261213)
    p.add_argument("--cap",type=int,required=True)
    p.add_argument("--width",type=int)
    with sdpa_kernel(SDPBackend.MATH):profile(p.parse_args())
