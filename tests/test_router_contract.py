import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
import torch
from opex.router_probe import context_query,classification


def test_router_query_ignores_answer_and_full_macro_includes_missing_class():
    a={'prompt':'schema and request only','answer':'secret value','labels':{'x':{'action':'transform'}}}
    b=dict(a,answer='different target',labels={})
    assert context_query(a,'x')==context_query(b,'x')
    result=classification(torch.tensor([0,0,0]),torch.tensor([0,1,2]))
    assert result['confusion']==[[1,0,0],[1,0,0],[1,0,0]]
    assert result['per_class_f1']==[0.5,0.0,0.0]
    assert abs(result['macro_f1']-1/6)<1e-8
