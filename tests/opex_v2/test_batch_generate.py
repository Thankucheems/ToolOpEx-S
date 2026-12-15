from pathlib import Path
import sys
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"repo"),str(ROOT/".local/opex_v2/deps")]
from opex_v2.encoding import Prompt
from opex_v2.batch_generate import decode,choose
from opex_v2.generate import generate,greedy
from opex_v2.prefix import Prefix,Invalid
from test_training import engine,torch

class Codec:
    pieces={0:b'{"arg":',1:b'"',2:b'c',3:b'a',4:b'"}',5:b'{"arg":"',6:b'}'}
    @staticmethod
    def decode(content,**kwargs):
        return b"".join(Codec.pieces.get(k,b'?') for k in content).decode()

Codec.tok=Codec
SPEC=dict(type="object",properties={"arg":{"type":"string"}},required=["arg"])
PROMPTS=[Prompt([7,6,1,2],{"/arg":(0,2)},SPEC,[],""),
         Prompt([7,6,3,2,1,0,5],{"/arg":(1,4)},SPEC,[],"")]

@pytest.mark.parametrize("arm",["B0","I","R","E","B2"])
@pytest.mark.parametrize("strict",[True,False])
def test_matches_scalar(arm,strict):
    e=engine(arm)
    with torch.no_grad():
        for b in e.blocks:b.B.normal_(0,.1)
    model=e.model.eval()
    seeds=[17,35]
    batch,_=decode(model,e.blocks,Codec,PROMPTS,constrained=strict,seeds=seeds,details=[0,1],limit=12)
    for i,prompt in enumerate(PROMPTS):
        ref=generate(model,e.blocks,Codec,prompt,constrained=strict,random_seed=seeds[i],details=True,limit=12)
        for key in ("ids","raw","finish","fallback"):assert ref[key]==batch[i][key]
        for x,y in zip(ref["trace"],batch[i]["trace"],strict=True):
            assert x["state"]==y["state"] and x["rank"]==y["rank"]
            for layer,gates in x["gates"].items():
                assert y["gates"][layer]==pytest.approx(gates,abs=1e-6)


def test_no_legal_and_tied():
    x=torch.ones(100)
    pairs=[(1.,k) for k in range(33)]
    p=Prefix(SPEC)
    assert choose(x,pairs,p,Codec,True)[0]==0
    with pytest.raises(Invalid):greedy(x,Prefix(SPEC).advance(b'{"arg":"hi"}'),Codec,True)
