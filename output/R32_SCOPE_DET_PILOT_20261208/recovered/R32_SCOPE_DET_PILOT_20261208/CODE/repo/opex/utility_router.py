"""Utility-class heads and downstream-CALIB selection; no operation labels as targets."""
import random
import torch
from torch.nn import functional as F

THRESHOLDS=(-2.0,0.0,0.05,0.1,0.2,0.4,0.6,0.8,2.0)


def policy_counts(enabled,base,adapted):
    assert enabled.dtype==base.dtype==adapted.dtype==torch.bool
    return dict(n=len(base),correct=int(torch.where(enabled,adapted,base).sum()),
        activated=int(enabled.sum()),fixes=int((enabled & adapted & ~base).sum()),
        harms=int((enabled & base & ~adapted).sum()),shared_correct=int(base.sum()),
        adapted_correct=int(adapted.sum()),oracle_correct=int((base|adapted).sum()))


def choose_threshold(utility,base,adapted,epoch):
    candidates=[]
    for threshold in THRESHOLDS:
        counts=policy_counts(utility>threshold,base,adapted)
        key=(counts['correct'],-counts['harms'],-counts['activated'],-epoch,threshold)
        candidates.append((key,dict(epoch=epoch,threshold=threshold,counts=counts)))
    return max(candidates,key=lambda x:x[0])


def fit_head(x,y,vx,base,adapted,seed):
    assert y.dtype==torch.long and bool(((y>=0)&(y<=2)).all())
    head=torch.nn.Linear(x.shape[1],3);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=0.01)
    rng=random.Random(seed);indices=list(range(len(x)));history=[];best_key=None
    for epoch in range(1,101):
        rng.shuffle(indices);losses=[]
        for start in range(0,len(indices),64):
            ix=indices[start:start+64];opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(x[ix]),y[ix]);loss.backward();opt.step();losses.append(float(loss.detach()))
        with torch.no_grad():
            probabilities=head(vx).softmax(-1);utility=probabilities[:,2]-probabilities[:,0]
            key,choice=choose_threshold(utility,base,adapted,epoch)
        history.append(dict(train_ce=sum(losses)/len(losses),**choice))
        if best_key is None or key>best_key:
            best_key=key;selected=choice;state={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(state);head.eval()
    return head,selected,history
