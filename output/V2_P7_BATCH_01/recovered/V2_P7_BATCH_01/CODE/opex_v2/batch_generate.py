"""Left-padded exact greedy decoding. Finished rows are inert and never routed."""
import inspect
import time
import torch
from .encoding import STOPS
from .generate import transition,greedy
from .prefix import Prefix,Invalid
from .routing import Routing,Positions,forward


def positions(prompts,prefix):
    lookup,spans=[],[]
    for i,p in enumerate(prompts):
        offset=prefix-len(p.ids)
        lookup.append({})
        for field,(lo,hi) in p.spans.items():
            lookup[-1][field]=len(spans)
            spans.append((i,lo+offset,hi+offset))
    return lookup,spans


def choose(logits,pairs,parser,codec,constrained):
    raw=pairs[0][1]
    if not constrained:
        try:return raw,transition(parser,codec,raw) if parser else None,1
        except Invalid:return raw,None,1
    for i,(value,key) in enumerate(pairs):
        if value==pairs[-1][0]:break
        try:return key,transition(parser,codec,key),i+1
        except Invalid:pass
    return greedy(logits,parser,codec,True)


@torch.no_grad()
def decode(model,blocks,codec,prompts,*,constrained=True,limit=512,seeds=None,details=(),
           intervention=None,observer=None):
    if model.training or not prompts:raise ValueError("eval mode and nonempty batch required")
    start=time.perf_counter()
    n=len(prompts)
    device=model.device
    base=model.get_base_model() if hasattr(model,"get_base_model") else model
    keep={"logits_to_keep":1} if "logits_to_keep" in inspect.signature(base.forward).parameters else {}
    prefix=max(len(p.ids) for p in prompts)
    if blocks:lookup,spans=positions(prompts,prefix)
    inputs=torch.tensor([[0]*(prefix-len(p.ids))+p.ids for p in prompts],device=device)
    lengths=torch.tensor([len(p.ids) for p in prompts],device=device).view(n,1)
    mask=(torch.arange(prefix,device=device)>=prefix-lengths).long()
    pos=(mask.cumsum(-1)-1).clamp_min(0)
    parsers=[Prefix(p.spec) for p in prompts]
    rng=[torch.Generator().manual_seed(s) for s in (seeds if seeds is not None else [0]*n)]
    assert len(rng)==n
    out=[dict(ids=[],finish="cap",trace=[],active=0,masked=0) for _ in prompts]
    live=list(range(n))
    cache,kv={},None
    seconds=dict(prefill=0.,decode=0.,selection=0.)
    for t in range(limit):
        begin=time.perf_counter()
        routes,sites,leaves={},[],[]
        for i in live:
            path,state=parsers[i].route() if parsers[i] else (None,0)
            field=prompts[i].field(path) if blocks else None
            routes[i]=(path,field,state,len(sites))
            if blocks and path is not None:
                sites.append((i,0 if t else prefix-1,lookup[i][field],state))
                leaves.append((i,path))
                out[i]["active"]+=1
        ctx=Routing(Positions(spans if blocks else [],sites,leaves),cache,incremental=t>0,
            random_generator=rng,intervention=intervention or {})
        res=forward(model,blocks,ctx,input_ids=inputs,position_ids=pos,attention_mask=mask,
            past_key_values=kv,use_cache=True,**keep)
        kv=res.past_key_values
        logits=res.logits[:,-1].float()
        m=min(33,logits.shape[-1])
        values,indices=logits.topk(m)
        if not bool(logits.isfinite().all()):raise FloatingPointError("nonfinite token scores")
        seconds["decode" if t else "prefill"]+=time.perf_counter()-begin
        begin=time.perf_counter()
        if observer is not None:observer(t,live,logits,routes,ctx)
        vals,idxs=values.tolist(),indices.tolist()
        selected=[0]*n
        again=[]
        for i in live:
            obj=out[i]
            parser=parsers[i]
            pairs=sorted(zip(vals[i],idxs[i]),key=lambda z:(-z[0],z[1]))
            if pairs[0][0]==pairs[-1][0]:
                top=logits[i].argsort(descending=True,stable=True)[:m]
                pairs=list(zip(logits[i,top].tolist(),top.tolist()))
            try:
                token,nxt,rank=choose(logits[i],pairs,parser,codec,constrained)
            except Invalid:
                obj["finish"]="no_candidate"
                continue
            if i in details:
                path,key,state,slot=routes[i]
                rec=ctx.record if path is not None else {}
                obj["trace"].append(dict(index=t,path=path,field=key,state=state,
                    mode=parser.mode if parser else "fallback",raw=pairs[0][1],
                    top3=pairs[:3],selected=token,score=float(logits[i,token]),rank=rank,
                    chosen={str(k):v["chosen"][slot].tolist() for k,v in rec.items()},
                    gates={str(k):v["gates"][slot].tolist() for k,v in rec.items()}))
            obj["ids"].append(token)
            obj["masked"]+=int(rank!=1)
            if token in STOPS:obj["finish"]="eos"
            else:
                selected[i]=token
                parsers[i]=nxt
                again.append(i)
        seconds["selection"]+=time.perf_counter()-begin
        live=again
        if not live:break
        inputs=torch.tensor(selected,dtype=torch.long,device=device).view(n,1)
        pos=lengths+t
        # A finished row receives dummy tokens. No cross-row keys or active sites.
        mask=torch.cat((mask,mask.new_ones((n,1))),dim=1)
        del res,ctx,logits
    for obj,parser in zip(out,parsers):
        content=obj["ids"][:-1] if obj["finish"]=="eos" else obj["ids"]
        obj.update(raw=codec.tok.decode(content,skip_special_tokens=False),fallback=parser is None)
    seconds.update(total=time.perf_counter()-start,count=n,prefix=prefix,
        prompt_tokens=sum(len(p.ids) for p in prompts),answer_tokens=sum(len(o["ids"]) for o in out),
        processed=n*(prefix+t))
    return out,seconds
