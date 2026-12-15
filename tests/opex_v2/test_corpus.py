from pathlib import Path
from collections import Counter
import sys
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"repo"),str(ROOT/"tools/opex_v2")]
from opex_v2.natural import classify,annotate,numeric_matches
from opex_v2.schema import schema
from opex_v2.io import rows,load,digest
from opex_v2.blueprints import execute
from opex_v2.release_language import clear_context
from opex_v2.language import templates,MEANING
from training_corpus import BANK,BASE
from revise_train import improve


def test_no_standalone_reference_in_intents():
    bank=templates(BANK)
    for k in [*MEANING,"alert"]:
        assert all("{tag}" not in clear_context(s) for _,s in bank[k])


def test_uppercase_after_background():
    src=BASE/"train_candidate_01/private.jsonl"
    n=0
    for b in rows(src):
        if not b["origins"][0]["template"] in ("a.12","a.64"):continue
        before=execute(b)[0]
        fixed=improve(b)
        assert fixed["sources"]["s0_b"] in fixed["query"]
        assert before==execute(fixed)[0]
        n+=int(fixed["lineage"].get("change")=="proper name")
    assert n==37


def test_manifest_and_isolation():
    data=BASE/"synthetic/TRAIN"
    meta=load(data/"MANIFEST.json")
    assert meta["groups"]==14000
    for key,sha in meta["files"].items():assert sha==digest(data/(key+".jsonl"))
    ids=set()
    for x in rows(data/"examples.jsonl"):
        assert set(x)=={"tool","query","arguments","id"}
        ids.add(x["id"])
    assert len(ids)==meta["rows"]==16000


def test_rate_needs_contract_and_scale():
    x={"type":"number","description":"Annual rate as a decimal"}
    assert classify("rate",.05,x,"Input rate of 5%.",{"rate":.05})["labels"]==["E4"]
    assert not classify("rate",.05,{"type":"number"},"Rate of 5%.",{"rate":.05})["active"]
    assert not classify("rate",.05,x,"A rate of 5% and a rate of 7%.",{"rate":.05})["active"]
    assert not classify("rate",5,x,"A rate of 5%.",{"rate":5})["active"]


@pytest.mark.parametrize("q,val,hit",[("pay 70.",70,True),("pay 70.3.",70,False),
             ("label t70",70,False),("person is 170.",70,False),("70,000",70,False),
             ("70,000",70000,True),("discount -70",70,False)])
def test_numbers(q,val,hit):
    assert bool(numeric_matches(val,q))==hit


def test_boolean_and_omission():
    t=dict(parameters={"descending":{"type":"bool","description":"If true, descending order."}})
    sp=schema(t)[0]
    for q,answer,want in (("Sort ascending.",False,["E2"]),("Ascending or descending?",True,[]),
              ("Sort them.",False,[]),("Sort descending.",False,[])):
        assert annotate(dict(query=q,arguments={"descending":answer}),sp)["/descending"]["labels"]==want
    assert annotate(dict(query="Sort.",arguments={}),sp)=={}


def test_unseen_numeric_combination_is_not_an_operation():
    # The numbers sum to 42 by chance, but the visible request does not ask for a sum.
    assert not classify("size",42,{"type":"integer"},"Two lines: 11 units and 31 units.",{"size":42})["active"]
