"""Value-only down increments. Never pass supervision to the forward path."""
from dataclasses import dataclass, field
import torch
from torch import nn
from torch.nn import functional as F
from .io import fingerprint


def seed_for(seed, stream):
    return int(fingerprint([seed,stream])[:8],16)


@dataclass
class Positions:
    # Active batch, logit position, prompt span index, parser state.
    spans: list
    sites: list
    leaves: list

    @classmethod
    def build(cls,prompts,trajectories,incremental=False):
        spans,sites,leaves = [],[],[]
        for b,(prompt,trace) in enumerate(zip(prompts,trajectories,strict=True)):
            offset = 0 if incremental else len(prompt.ids)-1
            lookup = {}
            for key,(lo,hi) in prompt.spans.items():
                lookup[key] = len(spans)
                spans.append((b,lo,hi))
            for t,(path,key,state) in enumerate(trace):
                if path is not None:
                    sites.append((b,offset+t,lookup[key],state))
                    leaves.append((b,path))
        return cls(spans,sites,leaves)


@dataclass
class Routing:
    positions: Positions
    cache: dict = field(default_factory=dict)
    incremental: bool = False
    record: dict = field(default_factory=dict)
    intervention: dict = field(default_factory=dict)
    random_generator: object = None
    tensors: object = None
    random_choices: dict = field(default_factory=dict)

    def indices(self, device):
        if self.tensors is None:
            self.tensors = torch.tensor(self.positions.sites,device=device,dtype=torch.long).T.unbind()
        return self.tensors


class Router(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.context = nn.Linear(d,128,bias=False)
        self.field = nn.Linear(d,128,bias=False)
        self.state = nn.Embedding(17,128)
        self.readout = nn.Linear(128,4)

    def forward(self,h,field,state):
        return self.readout(F.silu(self.context(h)+self.field(field)+self.state(state))).softmax(-1)


class Block(nn.Module):
    """Uses the original Llama MLP's projections and nonlinearity."""
    def __init__(self,mlp,layer,arm):
        super().__init__()
        self.core = mlp
        self.layer,self.arm = layer,arm
        d,m = mlp.down_proj.weight.shape
        self.conditions = None
        self.single = arm in ("B1","B2","B1_Aux")
        n = 1 if self.single else 4
        rank = (32 if arm=="B2" else 16) if self.single else 8
        self.A = nn.Parameter(torch.empty(n,rank,m))
        self.B = nn.Parameter(torch.zeros(n,d,rank))
        for a in self.A.unbind():
            nn.init.kaiming_uniform_(a,a=5**0.5)
        self.router = None

    def forward(self,h):
        ctx = self.conditions
        if ctx is None:
            raise RuntimeError("missing prefix context")
        u = self.core.act_fn(self.core.gate_proj(h))*self.core.up_proj(h)
        base = self.core.down_proj(u)
        if self.router is not None and not ctx.incremental:
            means = [h[b,start:end].float().mean(0) for b,start,end in ctx.positions.spans]
            ctx.cache[self.layer] = torch.stack(means) if means else None
        if not ctx.positions.sites:
            return base
        bi,ti,fi,si = ctx.indices(h.device)
        x = u[bi,ti].float()
        p = None
        if self.router is not None:
            p = self.router(h[bi,ti].float(),ctx.cache[self.layer][fi],si)
        if self.single:
            idx = torch.zeros((len(x),1),device=h.device,dtype=torch.long)
            weights = x.new_ones(len(x),1)
        elif self.arm=="R":
            if ctx.random_generator is None:
                raise ValueError("a separate random routing stream is required")
            # Non-reentrant gradient checkpointing replays this same layer.
            # Re-evaluate the sort but do not advance the stream on replay.
            if self.layer not in ctx.random_choices:
                if isinstance(ctx.random_generator,list):
                    # One stream per sequence, so co-batching never changes R at inference.
                    ctx.random_choices[self.layer]=torch.stack([
                        torch.rand(4,generator=ctx.random_generator[b]) for b,_ in ctx.positions.leaves])
                else:
                    ctx.random_choices[self.layer]=torch.rand(len(x),4,generator=ctx.random_generator)
            idx=ctx.random_choices[self.layer].argsort(dim=-1,stable=True)[:,:2].to(h.device)
            weights = x.new_full((len(x),2),0.5)
        else:
            idx = p.argsort(dim=-1,descending=True,stable=True)[:,:2]
            selected = p.gather(1,idx)
            weights = selected/selected.sum(1,keepdim=True)
        # Dense implementation. Exactly two nonzero weights, no speedup claim.
        gates = x.new_zeros((len(x),len(self.A))).scatter(1,idx,weights)
        edit = ctx.intervention.get(self.layer,{})
        if "gates" in edit:
            gates = edit["gates"]
        if "off" in edit:
            gates = gates.clone()
            gates[:,edit["off"]] = 0
            if edit.get("renormalize"):
                gates = gates/gates.sum(-1,keepdim=True).clamp_min(1e-12)
        pieces = []
        for k in range(len(self.A)):
            j = edit.get("replace",{}).get(k,k)
            pieces.append(F.linear(F.linear(x,self.A[j]),self.B[j])*gates[:,k:k+1])
        delta = 2.0*sum(pieces)
        ctx.record[self.layer] = dict(prob=p,chosen=idx,gates=gates,delta=delta)
        # Every (batch, time) is unique, no CUDA scatter-add collisions.
        output = base.clone()
        output[bi,ti] = base[bi,ti]+delta.to(base.dtype)
        return output


def attach(model,arm,seed,last=8):
    if arm not in ("B1","B2","B1_Aux","E","I","R","H"):
        raise ValueError(arm)
    layers = model.get_base_model().model.layers
    if last>len(layers) or last<1:
        raise ValueError(last)
    blocks = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed_for(seed,"down"))
        for i in range(len(layers)-last,len(layers)):
            core = layers[i].mlp
            block = Block(core,i,arm)
            blocks.append(block)
            layers[i].mlp = block
        torch.random.default_generator.manual_seed(seed_for(seed,"router"))
        for block in blocks:
            if arm in ("E","I","H","B1_Aux"):
                block.router = Router(block.B.shape[1])
            block.to(device=block.core.down_proj.weight.device)
    return blocks


def forward(model,blocks,ctx,**kwargs):
    for block in blocks:
        block.conditions = ctx
    try:
        return model(**kwargs)
    finally:
        for block in blocks:
            block.conditions = None


def auxiliary(ctx,arm,targets=None):
    """Targets are (sample index, leaf pointer) -> zero-based trusted labels."""
    if targets is not None and arm not in ("E","H","B1_Aux"):
        raise ValueError("supervision unavailable")
    if not ctx.record or arm in ("B1","B2","R"):
        return 0.,0.
    records = list(ctx.record.values())
    prob = torch.stack([r["prob"] for r in records])
    balance = 0.
    if arm != "B1_Aux":
        chosen = torch.stack([r["chosen"] for r in records])
        freq = F.one_hot(chosen,num_classes=4).float().mean((1,2))
        balance = 4*(freq.detach()*prob.mean(1)).sum(1).mean()
    terms = []
    positions = {}
    for i,key in enumerate(ctx.positions.leaves):
        positions.setdefault(key,[]).append(i)
    for key,idx in positions.items():
        labels = sorted(set((targets or {}).get(key,())))
        if labels:
            avg = prob[:,idx].mean((0,1))
            terms.append(-(avg[labels]+1e-8).log().mean())
    return balance,torch.stack(terms).mean() if terms else 0.
