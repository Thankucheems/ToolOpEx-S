"""Greedy selection with bytewise validity on the final token distribution."""
import torch
from .encoding import STOPS
from .prefix import Prefix,Invalid
from .routing import Routing,Positions,forward


def transition(parser,codec,token):
    if token in STOPS:
        if not parser.complete:
            raise Invalid("early stop")
        return parser
    if token not in codec.pieces:
        raise Invalid("special")
    return parser.advance(codec.pieces[token])


def greedy(logits,parser,codec,constrained):
    # Exact masked argmax by visiting descending candidates. If the first group
    # straddles a tie, use stable full ordering to avoid backend-dependent ties.
    if not constrained:
        token = int(logits.argmax())
        try:
            return token,transition(parser,codec,token) if parser else None,1
        except Invalid:
            return token,None,1
    n = min(len(logits),33)
    values,indices = logits.topk(n)
    pairs = sorted(zip(values.tolist(),indices.tolist()),key=lambda z:(-z[0],z[1]))
    start = 0
    for i,(val,k) in enumerate(pairs):
        if val==pairs[-1][0]:
            break
        try:
            return k,transition(parser,codec,k),i+1
        except Invalid:
            start += 1
    for i,k in enumerate(logits.argsort(descending=True,stable=True)[start:].tolist(),start):
        try:
            return k,transition(parser,codec,k),i+1
        except Invalid:
            pass
    raise Invalid("no legal token")


@torch.no_grad()
def generate(model,blocks,codec,prompt,*,constrained=True,limit=512,random_seed=0,details=False):
    parser = Prefix(prompt.spec)
    cache,kv = {},None
    ids = prompt.ids
    generated,trace = [],[]
    finish = "cap"
    rng = torch.Generator().manual_seed(random_seed)
    for i in range(limit):
        path,state = parser.route() if parser else (None,0)
        route = (path,prompt.field(path),state)
        ctx = Routing(Positions.build([prompt],[[route]],i>0),cache,incremental=i>0,random_generator=rng)
        inputs = torch.tensor([ids],device=model.device)
        result = forward(model,blocks,ctx,input_ids=inputs,past_key_values=kv,use_cache=True)
        kv = result.past_key_values
        logits = result.logits[0,-1].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite token scores")
        try:
            token,nxt,rank = greedy(logits,parser,codec,constrained)
        except Invalid:
            finish = "no_candidate"
            break
        if details:
            trace.append(dict(index=i,path=path,field=route[1],state=state,raw=int(logits.argmax()),
                selected=token,rank=rank,mode=parser.mode if parser else "fallback",
                gates={str(l):r["gates"][0].tolist() for l,r in ctx.record.items()}))
        generated.append(token)
        if token in STOPS:
            finish = "eos"
            break
        parser = nxt
        ids = [token]
    content = generated[:-1] if finish=="eos" else generated
    return dict(ids=generated,raw=codec.tok.decode(content,skip_special_tokens=False),
                finish=finish,fallback=parser is None,trace=trace)
