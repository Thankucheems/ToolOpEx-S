"""Shared batch calendar and reproducible optimizer. No model imports from corpus tools."""
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass
import hashlib
import inspect
import os
import random
import torch
from torch.nn import functional as F

from .baseline import standard
from .material import SUPERVISED,stream,rate
from .io import digest,fingerprint

@dataclass
class Batch:
    inputs: torch.Tensor
    mask: torch.Tensor
    positions: torch.Tensor
    target: torch.Tensor
    prefix: int
    rows: list


def collate(rows,device):
    # Align last user-template tokens, then pad after the last answer prefix.
    # Only y[0..n-2] is fed back, all of y including EOS contributes to CE.
    prefix=max(len(s.prompt) for s in rows)
    length=max(len(s.answer) for s in rows)
    x,m,y=[],[],[]
    for s in rows:
        left=prefix-len(s.prompt)
        right=length-len(s.answer)
        x.append([0]*left+s.prompt+s.answer[:-1]+[0]*right)
        m.append([0]*left+[1]*(len(s.prompt)+len(s.answer)-1)+[0]*right)
        y.append(s.answer+[-100]*right)
    inputs,mask,target=(torch.tensor(v,device=device,dtype=torch.long) for v in (x,m,y))
    pos=(mask.cumsum(-1)-1).clamp_min(0)
    return Batch(inputs,mask,pos,target,prefix,rows)


def route_coordinates(batch):
    from .routing import Positions
    spans,sites,leaves=[],[],[]
    for i,s in enumerate(batch.rows):
        left=batch.prefix-len(s.prompt)
        mapping={}
        for key,(lo,hi) in s.spans.items():
            mapping[key]=len(spans)
            spans.append((i,lo+left,hi+left))
        for j,(path,key,state) in enumerate(s.routes):
            if path is None:continue
            sites.append((i,batch.prefix-1+j,mapping[key],state))
            leaves.append((i,path))
    return Positions(spans,sites,leaves)


def init_model(raw,arm,seed,last=8):
    model=standard(raw,stream(seed,"qv"))
    blocks=[]
    if arm!="B0":
        from .routing import attach
        blocks=attach(model,arm,seed,last=last)
    return model,blocks


def losses(logits,targets):
    loss=F.cross_entropy(logits.float().flatten(0,1),targets.flatten(),ignore_index=-100,reduction="none")
    return (loss.view_as(targets).sum(1)/(targets!=-100).sum(1)).mean()


def hash_state(x):
    h=hashlib.sha256()
    def update(z):
        if torch.is_tensor(z):
            t=z.detach().contiguous().cpu()
            h.update(str((t.shape,t.dtype)).encode())
            h.update(t.view(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(z,dict):
            for k in sorted(z,key=repr):update(k);update(z[k])
        elif isinstance(z,(tuple,list)):
            for a in z:update(a)
        else:h.update((repr(z)+"\n").encode())
    update(x)
    return h.hexdigest()


def module_name(name):
    if "lora_" in name:return "qv"
    if name.endswith(".mlp.A"):return "A"
    if name.endswith(".mlp.B"):return "B"
    if ".mlp.router." in name:return "router"
    raise ValueError(name)


class Engine:
    def __init__(self,model,blocks,arm,seed,steps,peak,*,checkpoint=False,balance=.01):
        self.model,self.blocks,self.arm=model,blocks,arm
        assert bool(blocks)==(arm!="B0")
        self.device=model.device
        self.params={n:p for n,p in model.named_parameters() if p.requires_grad}
        self.parts={n:module_name(n) for n in self.params}
        if arm=="B0":assert set(self.parts.values())=={"qv"}
        self.optimizer=torch.optim.AdamW(list(self.params.values()),lr=peak,betas=(.9,.999),eps=1e-8,
            weight_decay=.01,foreach=False,fused=False)
        self.peak,self.steps,self.index,self.balance=peak,steps,0,balance
        self.random_route=torch.Generator().manual_seed(stream(seed,"random_route"))
        self.partial_head="logits_to_keep" in inspect.signature(model.get_base_model().forward).parameters
        self.checkpoint=checkpoint
        if checkpoint:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})

    @contextmanager
    def compute(self,batch,*,edit=None):
        # Scope encloses backward too: checkpoint recomputation uses exactly the same positions.
        kwargs=dict(input_ids=batch.inputs,attention_mask=batch.mask,position_ids=batch.positions,use_cache=False)
        length=batch.target.shape[1]
        if self.partial_head:kwargs["logits_to_keep"]=length
        ctx=None
        if self.blocks:
            from .routing import Routing
            ctx=Routing(route_coordinates(batch),random_generator=self.random_route,intervention=edit or {})
            for block in self.blocks:block.conditions=ctx
        try:
            outputs=self.model(**kwargs)
            logits=outputs.logits[:,-length:]
            yield logits,ctx
        finally:
            for block in self.blocks:block.conditions=None

    def objective(self,batch,logits,ctx,targets):
        ce=losses(logits,batch.target)
        balance=op=0.
        if targets is not None and self.arm not in SUPERVISED:raise ValueError("forbidden labels")
        if self.blocks:
            from .routing import auxiliary
            labels=None
            if self.arm in SUPERVISED:
                if targets is None:raise ValueError("missing supervision file")
                labels={(i,k):v for i,s in enumerate(batch.rows) for k,v in targets[s.uid].items()}
            balance,op=auxiliary(ctx,self.arm,labels)
        return ce+self.balance*balance+.1*op,ce,balance,op

    def update(self,rows,targets=None,*,audit=False):
        self.model.train()
        batch=collate(rows,self.device)
        lr=rate(self.index+1,self.steps,self.peak)
        for group in self.optimizer.param_groups:group["lr"]=lr
        self.optimizer.zero_grad(set_to_none=True)
        with self.compute(batch) as (logits,ctx):
            total,ce,bal,op=self.objective(batch,logits,ctx,targets)
            if ctx is not None and ctx.record:
                selected=torch.stack([v["chosen"] for v in ctx.record.values()])
                usage=F.one_hot(selected,num_classes=1 if self.blocks[0].single else 4).sum((1,2))
            else:usage=None
            total.backward()
        norm=torch.nn.utils.clip_grad_norm_(list(self.params.values()),1.0,error_if_nonfinite=True,foreach=False)
        grad=hash_state({k:p.grad for k,p in self.params.items()}) if audit else None
        self.optimizer.step()
        self.index+=1
        scalars=[float(torch.as_tensor(v).detach()) for v in (total,ce,bal,op,norm)]
        record=dict(step=self.index,lr=lr,loss=scalars[0],ce=scalars[1],balance=scalars[2],op=scalars[3],
            grad_norm=scalars[4],ids=[s.uid for s in rows],prompt_tokens=sum(len(s.prompt) for s in rows),
            answer_tokens=sum(len(s.answer) for s in rows),padded_tokens=batch.inputs.numel(),
            topk_by_layer=usage.tolist() if usage is not None else None)
        if audit:
            record.update(grad=grad,post=hash_state(self.params),adam=hash_state(self.optimizer.state_dict()),
                          rng=hash_state(self.rng()))
        return record

    def rng(self):
        return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if self.device.type=="cuda" else None,
            python=random.getstate(),route=self.random_route.get_state())

    def accumulate(self,rows,targets=None,*,width=1,audit=False):
        """Exact effective-batch weights. A detached pass estimates nothing:
        it counts all predicted assignments used as stop-gradient multipliers."""
        if len(rows)<=width:return self.update(rows,targets,audit=audit)
        if width<1:raise ValueError("invalid microbatch size")
        if targets is not None and self.arm not in SUPERVISED:raise ValueError("forbidden labels")
        self.model.train()
        lr=rate(self.index+1,self.steps,self.peak)
        for group in self.optimizer.param_groups:group["lr"]=lr
        self.optimizer.zero_grad(set_to_none=True)
        pieces=[rows[i:i+width] for i in range(0,len(rows),width)]
        use_balance=self.arm in ("E","I","H") and self.balance!=0
        stats=torch.zeros(4,device=self.device)
        padded=0
        actual=None
        count=sum(len(targets[x.uid]) for x in rows) if targets is not None else 0
        freq=None
        n_sites=0
        choices={}
        if use_balance:
            with torch.no_grad():
                for i,part in enumerate(pieces):
                    b=collate(part,self.device)
                    with self.compute(b) as (out,c):
                        if c.record:
                            chosen=torch.stack([z["chosen"] for z in c.record.values()])
                            choices[i]=chosen
                            local=F.one_hot(chosen,num_classes=4).sum((1,2))
                            freq=local if freq is None else freq+local
                            n_sites+=chosen.shape[1]
                    del out,c
                if freq is not None:freq=freq.float()/(2*n_sites)
        consistent=torch.ones((),dtype=torch.bool,device=self.device)
        for i,part in enumerate(pieces):
            b=collate(part,self.device)
            padded+=b.inputs.numel()
            with self.compute(b) as (logits,ctx):
                _,ce,_,op=self.objective(b,logits,ctx,targets)
                ce=ce*(len(part)/len(rows))
                bal=0.
                if count:op=op*(sum(len(targets[x.uid]) for x in part)/count)
                if ctx is not None and ctx.record:
                    rec=list(ctx.record.values())
                    indexes=torch.stack([z["chosen"] for z in rec])
                    local=F.one_hot(indexes,num_classes=1 if self.blocks[0].single else 4).sum((1,2))
                    actual=local if actual is None else actual+local
                    if use_balance:
                        consistent.logical_and_((choices[i]==indexes).all())
                        prob=torch.stack([z["prob"] for z in rec])
                        bal=4*(freq*prob.sum(1)/n_sites).sum(1).mean()
                    del rec
                total=ce+self.balance*bal+.1*op
                total.backward()
                stats+=torch.stack([torch.as_tensor(z,device=self.device).detach() for z in (total,ce,bal,op)])
            del logits,ctx,ce,total,op,bal
        if not bool(consistent):raise RuntimeError("assignment drift between counting pass and gradient")
        norm=torch.nn.utils.clip_grad_norm_(list(self.params.values()),1.0,error_if_nonfinite=True,foreach=False)
        grad=hash_state({k:p.grad for k,p in self.params.items()}) if audit else None
        self.optimizer.step()
        self.index+=1
        loss,ce,bal,op=stats.tolist()
        record=dict(step=self.index,lr=lr,loss=loss,ce=ce,balance=bal,op=op,grad_norm=float(norm),
            ids=[s.uid for s in rows],prompt_tokens=sum(len(s.prompt) for s in rows),
            answer_tokens=sum(len(s.answer) for s in rows),padded_tokens=padded,
            topk_by_layer=actual.tolist() if actual is not None else None,micro=width)
        if audit:
            record.update(grad=grad,post=hash_state(self.params),adam=hash_state(self.optimizer.state_dict()),
                          rng=hash_state(self.rng()))
        return record

    def save(self,path,contract):
        path=Path(path)
        tmp=path.with_suffix(".tmp")
        state=dict(arm=self.arm,step=self.index,steps=self.steps,peak=self.peak,balance=self.balance,
            trainable={n:p.detach() for n,p in self.params.items()},adam=self.optimizer.state_dict(),
            rng=self.rng(),contract=contract)
        with tmp.open("xb") as f:
            torch.save(state,f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
        return digest(path)

    def restore(self,path,contract):
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["contract"]==contract
        assert state["arm"]==self.arm and state["steps"]==self.steps and state["peak"]==self.peak
        assert state["balance"]==self.balance and set(state["trainable"])==set(self.params)
        with torch.no_grad():
            for n,p in self.params.items():p.copy_(state["trainable"][n])
        self.optimizer.load_state_dict(state["adam"])
        self.index=state["step"]
        rng=state["rng"]
        random.setstate(rng["python"])
        torch.set_rng_state(rng["cpu"])
        if rng["cuda"] is not None:torch.cuda.set_rng_state(rng["cuda"])
        self.random_route.set_state(rng["route"])


def export(engine,folder):
    """Plain PEFT weights and extra modules stored separately. No base tensor copies."""
    folder=Path(folder)
    folder.mkdir(exist_ok=False)
    engine.model.save_pretrained(folder/"adapter",safe_serialization=True,save_embedding_layers=False)
    if engine.blocks:
        extra={k:v.detach().cpu() for k,v in engine.params.items() if module_name(k)!="qv"}
        torch.save(extra,folder/"extra.pt")
    return {p.relative_to(folder).as_posix():digest(p) for p in folder.rglob("*") if p.is_file()}
