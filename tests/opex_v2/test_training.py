import sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"repo"),str(ROOT/".local/opex_v2/deps")]
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from opex_v2.material import ARMS,Sample,calendar,rate,SUPERVISED,dataset
from opex_v2.training import Engine,init_model,export,collate,losses,hash_state
from opex_v2.baseline import reload_standard
from opex_v2.io import save,digest

torch.set_num_threads(1)
Z=(None,None,0)
V=("/arg","/arg",2)
SAMPLES=[Sample("x",[1,2,3,4,5],[9,10,11,12,2],{"/arg":(2,4)},[Z,V,V,Z,Z]),
         Sample("y",[1,3,4],[14,6,2],{"/arg":(1,2)},[Z,V,Z])]
LABELS={"x":{"/arg":[0]},"y":{"/arg":[1,3]}}


def raw():
    torch.manual_seed(42)
    return LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=32,num_attention_heads=4,
        num_key_value_heads=2,intermediate_size=64,num_hidden_layers=2,attention_dropout=0.0))


def engine(arm,checkpoint=False):
    m,b=init_model(raw(),arm,61,last=2)
    return Engine(m,b,arm,61,10,.001,checkpoint=checkpoint)


@pytest.mark.parametrize("arm",sorted(ARMS))
def test_replay_and_checkpoint(arm,tmp_path):
    labels=LABELS if arm in SUPERVISED else None
    e=engine(arm,True)
    one=e.update(SAMPLES,labels,audit=True)
    two=e.update(SAMPLES,labels,audit=True)
    p=tmp_path/"step.pt"
    e.save(p,{"ids":"same"})
    three=e.update(SAMPLES,labels,audit=True)
    assert one["post"]!=two["post"]!=three["post"]
    new=engine(arm,True)
    assert one==new.update(SAMPLES,labels,audit=True)
    assert two==new.update(SAMPLES,labels,audit=True)
    fresh=engine(arm,True)
    fresh.restore(p,{"ids":"same"})
    assert three==fresh.update(SAMPLES,labels,audit=True)
    bare=engine(arm)
    assert one==bare.update(SAMPLES,labels,audit=True)
    assert two==bare.update(SAMPLES,labels,audit=True)
    hashes=export(fresh,tmp_path/"export")
    assert ("extra.pt" in hashes)==(arm!="B0")
    restored=reload_standard(raw(),tmp_path/"export/adapter").eval()
    ref={k:p for k,p in fresh.params.items() if ".lora_" in k}
    assert hash_state(ref)==hash_state({k:p for k,p in restored.named_parameters() if ".lora_" in k})


@pytest.mark.parametrize("arm",["B0","E","B1","I"])
def test_padding_positions(arm):
    e=engine(arm)
    labels=LABELS if arm in SUPERVISED else None
    e.update(SAMPLES,labels)
    e.model.eval()
    b=collate(SAMPLES,"cpu")
    with torch.no_grad(),e.compute(b) as (logits,ctx):
        references=[]
        for i,r in enumerate(SAMPLES):
            single=collate([r],"cpu")
            with e.compute(single) as (l,c):
                torch.testing.assert_close(l[0],logits[i,:len(r.answer)],atol=1e-6,rtol=1e-5)
                references.append(losses(l,single.target))
        torch.testing.assert_close(losses(logits,b.target),torch.stack(references).mean())


def test_calendars():
    values=SAMPLES*320+[SAMPLES[0]]
    c=calendar(values,11)
    assert len(c)==162 and len(c[-1])==1
    assert c==calendar(values,11) and c!=calendar(values,12)
    assert rate(5,100,.001)==.001 and rate(100,100,.001)==0


def test_removed_labels(tmp_path):
    hashes={}
    for name,contents in [("native.tokens",dict(id="x",prompt=[1,2],answer=[3])),
        ("native.routes",dict(id="x",spans={},routes=[Z]))]:
        f=tmp_path/(name+".jsonl")
        save(f,[contents],lines=True)
        hashes[f.name]=digest(f)
    save(tmp_path/"MANIFEST.json",{"files":hashes})
    for arm in ARMS-SUPERVISED:
        samples,labels,opened=dataset(tmp_path,arm,"Natural")
        assert labels is None and len(opened)==(1 if arm=="B0" else 2)
        engine(arm).update(samples)
    for arm in SUPERVISED:
        with pytest.raises(FileNotFoundError):dataset(tmp_path,arm,"Natural")

@pytest.mark.parametrize("arm",["E","I","B1","B0","H","B1_Aux"])
def test_effective_batch(arm):
    full=engine(arm,True)
    split=engine(arm,True)
    labels={"x":LABELS["x"],"y":{}} if arm in SUPERVISED else None
    for _ in range(2):
        a=full.update(SAMPLES,labels)
        b=split.accumulate(SAMPLES,labels,width=1)
        for k in ("loss","ce","balance","op","grad_norm"):
            assert a[k]==pytest.approx(b[k],rel=2e-5,abs=2e-6)
        assert a["topk_by_layer"]==b["topk_by_layer"]
        for n,p in full.params.items():
            other=split.params[n].grad
            if p.grad is not None:torch.testing.assert_close(p.grad,other,rtol=5e-4,atol=3e-6)
