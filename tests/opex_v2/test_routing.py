import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"repo"),str(ROOT/".local/opex_v2/deps")]
import torch
import pytest
from transformers import LlamaConfig,LlamaForCausalLM
from opex_v2.baseline import standard,reload_standard,answer_loss
from opex_v2.routing import Positions,Routing,attach,forward,auxiliary,seed_for
from opex_v2.encoding import Prompt

torch.set_num_threads(1)
X = torch.tensor([[5,6,7,8,9,10,11,12,13]])
LABEL = X.clone()
LABEL[:,:4] = -100
PROMPT = Prompt([5,6,7,8],{"/id":(1,3)}, {}, [],"")
Z = (None,None,0)
V = ("/id","/id",2)
TRACE = [Z,V,V,Z,Z,Z]

def raw():
    torch.manual_seed(177)
    return LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=32,
        num_attention_heads=4,num_key_value_heads=2,intermediate_size=64,num_hidden_layers=2,
        attention_dropout=0.0))

def build(arm):
    model = standard(raw(),seed_for(123,"qv"))
    blocks = [] if arm=="B0" else attach(model,arm,123,2)
    model.eval()
    return model,blocks

def ctx():
    return Routing(Positions.build([PROMPT],[TRACE]),random_generator=torch.Generator().manual_seed(88))

def test_standard_nonzero_adapter_round_trip(tmp_path):
    m,_ = build("B0")
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=0.01)
    initial = m(X).logits
    ans = answer_loss(initial,LABEL)
    assert torch.allclose(ans,m(X,labels=LABEL).loss)
    ans.backward()
    opt.step()
    m.save_pretrained(tmp_path)
    recovered = reload_standard(raw(),tmp_path).eval()
    assert not torch.equal(m(X).logits,initial)
    assert torch.equal(m(X).logits,recovered(X).logits)

@pytest.mark.parametrize("arm",["B1","B2","E","I","R","H","B1_Aux"])
def test_zero_and_gradients(arm):
    m,blocks = build(arm)
    c = ctx()
    logits = forward(m,blocks,c,input_ids=X).logits
    assert torch.equal(logits,build("B0")[0](X).logits)
    targets = {(0,"/id"):[0,2,3]} if arm in ("E","H","B1_Aux") else None
    bal,op = auxiliary(c,arm,targets)
    if arm=="I":
        with pytest.raises(ValueError):
            auxiliary(c,arm,{(0,"/id"):[0]})
    (answer_loss(logits,LABEL)+0.01*bal+0.1*op).backward()
    for b in blocks:
        assert b.A.grad.abs().sum()==0 and b.B.grad.norm()>0
        picked = set(c.record[b.layer]["chosen"].flatten().tolist())
        for i in range(len(b.B)):
            assert (b.B.grad[i].norm()>0).item() == (i in picked)
        assert b.core.down_proj.weight.grad is None

def test_incremental_and_recompute_nonzero_routes():
    m,blocks = build("E")
    with torch.no_grad():
        for b in blocks:
            b.B.normal_(0,0.02)
        c = ctx()
        full = forward(m,blocks,c,input_ids=X,use_cache=False).logits
        disabled = ctx()
        disabled.intervention = {b.layer:{"off":[0,1,2,3]} for b in blocks}
        off = forward(m,blocks,disabled,input_ids=X,use_cache=False).logits
        assert torch.equal(off[:,:4],full[:,:4])
        assert (off[:,4]-full[:,4]).abs().max()>1e-5
        kv,cache = None,{}
        for i,t in enumerate(TRACE):
            step = Routing(Positions.build([PROMPT],[[t]],i>0),cache,incremental=i>0)
            out = forward(m,blocks,step,input_ids=X[:,3+i:4+i] if i else X[:,:4],
                          past_key_values=kv,use_cache=True)
            kv = out.past_key_values
            torch.testing.assert_close(out.logits[:,-1],full[:,3+i],atol=1e-6,rtol=1e-5)
            if t==V:
                for layer,r in step.record.items():
                    torch.testing.assert_close(r["gates"][0],c.record[layer]["gates"][i-1])
            else:
                assert not step.record
