import sys
from pathlib import Path
import pytest
from test_training import engine,SAMPLES,LABELS
from opex_v2.io import load,digest,canonical
from opex_v2.durable import journal,recover,usable
from opex_v2.schedule import width
from opex_v2.predict import partition
from types import SimpleNamespace


def test_rotation_resume(tmp_path):
    e=engine("E",True)
    refs=[]
    with (tmp_path/"updates.jsonl").open("xb") as log:
        for i in range(4):
            r=e.accumulate(SAMPLES,LABELS,width=1,audit=True)
            refs.append(r)
            log.write((canonical(r)+"\n").encode())
            journal(e,tmp_path,{"id":1},log)
    assert len(list(tmp_path.glob("*.pt")))==2
    assert load(usable(tmp_path))["step"]==4
    (tmp_path/"slot_1.pt").write_bytes(b"short")
    p=usable(tmp_path)
    assert load(p)["step"]==3
    new=engine("E",True)
    with pytest.raises(AssertionError):recover(new,p,digest(p),{"id":2})
    assert recover(new,p,digest(p),{"id":1})["step"]==3
    assert new.accumulate(SAMPLES,LABELS,width=1,audit=True)==refs[3]
    (tmp_path/"updates.jsonl").write_bytes(b"short")
    with pytest.raises(AssertionError):recover(new,p,digest(p),{"id":1})


def test_batch_shapes():
    prompts=[SimpleNamespace(ids=[1]*i) for i in [600,100,1000,30,140,201,7000]*8]
    groups=list(partition(prompts))
    assert sorted(i for g in groups for i in g)==list(range(len(prompts)))
    assert all(len(g)<=8 and (len(g)==1 or max(len(prompts[i].ids) for i in g)*len(g)<=4608) for g in groups)
    assert width(SAMPLES)==2
    for length,w in [(160,8),(500,4),(720,2),(1240,1)]:
        assert width([SimpleNamespace(prompt=[0]*length,answer=[1]*10)]*8)==w
