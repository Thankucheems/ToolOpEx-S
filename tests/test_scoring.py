import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
from opex.scoring import evaluate


def test_invalid_empty_gold_and_ambiguous_json():
    for text in ('broken','{"x":1,"x":2}','{"x":NaN}','{"x":1e999}'):
        row=evaluate(text,{}, {'x':{}})
        assert not row['valid'] and not row['p1_semantic']
    assert evaluate('{}',{}, {})['raw_typed_exact']


def test_type_and_default_boundaries():
    assert not evaluate('{"x":"1"}',{'x':1},{'x':{}})['raw_semantic']
    assert not evaluate('{"x":true}',{'x':1},{'x':{}})['raw_semantic']
    row=evaluate('{"x":1.0}',{'x':1},{'x':{}})
    assert row['raw_semantic'] and not row['raw_typed_exact']
    assert evaluate('{}',{'x':None},{'x':{'default':None}})['raw_semantic']
    assert not evaluate('{}',{'x':None},{'x':{}})['raw_semantic']


def test_extraction_and_raw_program_separation():
    row=evaluate('Answer: {"x":{"a":"}\\\""},"extra":2} trailing',
                 {'x':{'a':'}"'}},{'x':{}})
    assert row['valid'] and not row['full_json_object']
    assert not row['raw_semantic'] and row['p1_semantic']
    assert row['extra']==['extra']
