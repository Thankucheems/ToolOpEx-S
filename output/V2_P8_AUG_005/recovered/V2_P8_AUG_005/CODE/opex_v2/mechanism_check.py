"""Before selection: local gradients, fixed-prefix interventions and suffix/label controls."""
import argparse
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from .short_run import device_setup,ready,fresh,add_blocks,measure
from .training import Engine,collate,hash_state
from .io import digest,save,load
from .material import dataset,Sample,calendar
from .encoding import Codec
from .probe import TOOL,QUERY,GOLD,NESTED_TOOL,NESTED_QUERY,NESTED_GOLD,differences


def gradient_matrix(engine,row,labels):
    result={}
    b=collate([row],engine.device)
    engine.model.train()
    for i,kind in enumerate(("answer","balance","operation"),1):
        engine.optimizer.zero_grad(set_to_none=True)
        with engine.compute(b) as (logits,ctx):
            term=engine.objective(b,logits,ctx,labels)[i]
            term.backward()
        assert all(p.grad is None for p in engine.model.parameters() if not p.requires_grad)
        parts={}
        for part in set(engine.parts.values()):
            grads=[p.grad for k,p in engine.params.items() if engine.parts[k]==part and p.grad is not None]
            norms=[g.detach().float().norm() for g in grads]
            parts[part]=dict(n=len(grads),norm=float(torch.stack(norms).norm()) if norms else 0.)
        result[kind]=parts
    return result


def sample(codec,tool,query,gold):
    prompt=codec.prompt(tool,query)
    answer=codec.answer(gold)
    return Sample("fixture",prompt.ids,answer,prompt.spans,codec.trajectory(prompt,answer))


def narrow(row):
    index=next(i for i,route in enumerate(row.routes) if route[0] is not None)
    return Sample(row.uid,row.prompt,row.answer[:index+1],row.spans,row.routes[:index+1])


def isolated(engine,row):
    engine.model.train()
    engine.optimizer.zero_grad(set_to_none=True)
    b=collate([row],engine.device)
    with engine.compute(b) as (logits,ctx):
        loss=torch.nn.functional.cross_entropy(logits[:,-1],b.target[:,-1])
        loss.backward()
        stats={}
        for block in engine.blocks:
            ch=ctx.record[block.layer]["chosen"]
            assert len(ch)==1
            chosen=ch[0].tolist()
            norms={k:v.grad.flatten(1).norm(dim=1).tolist() for k,v in [("A",block.A),("B",block.B)]}
            assert all(norms["B"][j]>0 if j in chosen else norms["B"][j]==0 for j in range(4))
            assert all(norms["A"][j]==0 for j in range(4) if j not in chosen)
            stats[block.layer]=dict(selected=chosen,grads=norms)
    return stats


@torch.no_grad()
def local(engine,row,artificial):
    engine.model.eval()
    block=engine.blocks[-1]
    b=collate([row],engine.device)
    pair={}
    def before(m,args,result):pair["base"]=result
    def after(m,args,result):pair["final"]=result
    h1=block.core.down_proj.register_forward_hook(before)
    h2=block.register_forward_hook(after)
    layer=block.layer
    try:
        with engine.compute(b) as (logits,ctx):
            selected=ctx.record[layer]["chosen"][0].tolist()
            base_gate=ctx.record[layer]["gates"].clone()
        k=selected[0]
        replacement=next(i for i in range(4) if i not in selected)
        if artificial:
            state=block.B.clone()
            block.B.zero_()
            block.B[k].normal_(0,.015)
        def observe(edit):
            with engine.compute(b,edit={layer:edit}) as (logits,ctx):
                direct=pair["final"]-pair["base"]
                assert direct[:,:-1].count_nonzero()==0
                assert torch.equal(ctx.record[layer]["chosen"][0],torch.tensor(selected,device=engine.device))
                return logits[0,-1].clone(),direct[0,-1].clone(),ctx.record[layer]["gates"].tolist()
        primary,delta,gates=observe({})
        metrics={}
        for name,edit in [
            ("mask",dict(gates=base_gate,off=[k])),
            ("renormalized",dict(gates=base_gate,off=[k],renormalize=True)),
            ("substitute",dict(gates=base_gate,replace={k:replacement})),
            ("all_off",dict(gates=base_gate,off=[0,1,2,3]))]:
            edited,perturbed,weights=observe(edit)
            metrics[name]=dict(logits=differences(primary,edited),delta=float(perturbed.norm()),
                direct_difference=float((perturbed-delta).norm()),gates=weights)
        if artificial:
            for name in ("mask","substitute","all_off"):
                assert metrics[name]["logits"]["max_abs"]>0 and metrics[name]["delta"]==0
            block.B.copy_(state)
        return dict(layer=layer,gates=gates,selected=selected,replacement=replacement,
            original_norm=float(delta.norm()),outside_nonzero=0,edits=metrics)
    finally:
        h1.remove()
        h2.remove()


@torch.no_grad()
def causality(engine,row,changed,labels):
    engine.model.eval()
    a,b=(collate([s],engine.device) for s in (row,changed))
    common=0
    for i,j in zip(row.answer,changed.answer):
        if i!=j:break
        common+=1
    assert common<min(len(row.answer),len(changed.answer))
    assert row.routes[:common+1]==changed.routes[:common+1] and row.prompt==changed.prompt
    with engine.compute(a) as (x,c):
        logits=x[:,:common+1].clone()
        first=engine.objective(a,x,c,labels)
        alternate={row.uid:{k:[(z[0]+1)%4] for k,z in labels[row.uid].items()}}
        second=engine.objective(a,x,c,alternate)
        assert torch.equal(first[1],second[1]) and torch.equal(first[2],second[2]) and first[3]!=second[3]
        idx=sum(t[0]!=None for t in row.routes[:common+1])
        gates={l:r["gates"][:idx].clone() for l,r in c.record.items()}
    with engine.compute(b) as (y,d):
        suffix=differences(logits,y[:,:common+1])
        drift=max(float((d.record[l]["gates"][:idx]-v).abs().max()) for l,v in gates.items())
        assert suffix["max_abs"]==0 and drift==0
    return dict(common=common,route_positions=idx,logits=suffix,gates_max=drift,
        loss1=[float(term) for term in first],loss2=[float(term) for term in second])


def run(args):
    gpu=device_setup(args.seed,args.cap)
    out=Path(args.out)
    m=Path(args.data)/"train"
    assert args.manifest==digest(m/"MANIFEST.json")
    data,targets,opened=dataset(m,args.arm,"Augmented")
    model=fresh(args)
    blocks=add_blocks(model,args.arm,args.seed)
    model.eval()
    engine=Engine(model,blocks,args.arm,args.seed,len(calendar(data,args.seed)),1e-4,checkpoint=True)
    ready(args,engine,gpu,opened)
    frozen=lambda:hash_state({k:p for k,p in model.named_parameters() if not p.requires_grad})
    before=frozen()
    codec=Codec(args.model)
    row=sample(codec,TOOL,QUERY,GOLD)
    alt=sample(codec,TOOL,QUERY,{**GOLD,"net":26})
    assert len(row.answer)==len(alt.answer)
    labels={row.uid:{"/code":[0],"/net":[2]}}
    early=gradient_matrix(engine,row,labels)
    save(out/"ZERO.json",early)
    assert early["answer"]["A"]["norm"]==early["answer"]["router"]["norm"]==0
    previous=Path(args.data).parent/"runs"/"V2_P7_SMOKE_01"/"E"
    assert digest(previous/"step2.pt")=="d86b57062c99e25db96145b9730e04dbaf44f34b7b4a0fd759ff27e3ad93c0cd"
    engine.restore(previous/"step2.pt",load(previous/"INIT.json")["contract"])
    for k,v in load(previous/"INIT.json")["contract"]["opened"].items():assert opened[k]==v
    save(out/"CAUSAL.json",causality(engine,row,alt,labels))
    trained=gradient_matrix(engine,row,labels)
    save(out/"TRAINED.json",trained)
    assert all(v["norm"]>0 for v in trained["answer"].values())
    for key in ("balance","operation"):
        assert trained[key]["router"]["norm"]>0
        # Earlier expert layers can receive indirect signal through later hidden states.
    single=narrow(row)
    save(out/"ISOLATED.json",isolated(engine,single))
    save(out/"LOCAL.json",dict(trained=local(engine,single,False),artificial=local(engine,single,True)))
    assert before==frozen()
    save(out/"DONE.json",dict(frozen_sha=before,peak=measure()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for f in ("out","arm","model","data","manifest"):p.add_argument("--"+f,required=True)
    p.add_argument("--cap",type=int,required=True)
    p.add_argument("--width",type=int)
    p.add_argument("--seed",type=int,default=20261213)
    with sdpa_kernel(SDPBackend.MATH):run(p.parse_args())
