from pathlib import Path
import sys
import pytest
from decimal import Decimal, DecimalException

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.blueprints import calculate,verify,execute,compile_example,writing_packet,review_packet,LABEL
from opex_v2.io import load

CASES = [
    ("copy",["AbC-007–"],{},"AbC-007–"),
    ("select_role",[[dict(role="from",value="A"),dict(role="to",value="B")]],{"role":"to"},"B"),
    ("boolean",["deny"],{},False),
    ("enum_map",["newest"],{"map":{"newest":"recent"},"enum":["recent","old"]},"recent"),
    ("add",[0.1,0.2],{},Decimal("0.3")),
    ("subtract",[17,45],{},-28),("multiply",[0.25,40],{},10),
    ("divide",[7,8],{},Decimal(".875")),
    ("lower_bound",[-3,0],{},0),
    ("unit_scale",[15],{"source":"cm","target":"m"},Decimal("0.15")),
    ("percent_decimal",[3],{},Decimal("0.03")),
    ("fixed_decimal",[2.345],{"digits":2},"2.34"),
    ("fixed_decimal",[-2.355],{"digits":2},"-2.36"),
    ("date_format",["2024-02-29"],{"source":"iso","target":"compact"},"20240229"),
    ("lowercase",["Ab_C-8"],{},"ab_c-8"),
    ("uppercase",["x!"],{},"X!"),
    ("join",["a","B","C"],{"sep":"/"},"a/B/C")]


@pytest.mark.parametrize("op,args,options,expected",CASES)
def test_positive_preservation_and_invalid(op,args,options,expected):
    value = calculate(op,args,options)
    assert value == expected
    verify(op,args,value,options)
    # Any required transform has a separate preserve alternative.
    for v in args:
        if not isinstance(v,list):
            assert calculate("copy",[v],{}) == v
    with pytest.raises(ValueError):
        calculate(op,[],options)


@pytest.mark.parametrize("op,args,options",[
    ("select_role",[[{"role":"s","value":1},{"role":"s","value":2}]],{"role":"s"}),
    ("boolean",["mentioned"],{}),("divide",[2,3],{}),("divide",[4,0],{}),
    ("add",[True,1],{}),("unit_scale",[3],{"source":"cm","target":"kg"}),
    ("date_format",["2025-02-29"],{"source":"iso","target":"compact"}),
    ("date_format",["1/2/2026"],{"source":"mdy","target":"iso"}),
    ("enum_map",["not mentioned"],{"map":{},"enum":["a"]}),
    ("lowercase",["İ"],{}),("join",["x",2],{"sep":","}),
    ("fixed_decimal",[1.25],{"digits":-1})])
def test_invalid(op,args,options):
    with pytest.raises((ValueError,DecimalException,KeyError)):
        calculate(op,args,options)


def test_views_and_derived_supervision():
    assert set(LABEL) == set(load(ROOT/"data/TOOLOPEX_V2/v1/contracts/OPERATORS.json")["semantics"])
    b=dict(id="fixture",scenario="billing",style="concise",intent="record charge after credit",
           sources={"price":130,"credit":41},tool=dict(name="save",parameters={"net":{"type":"string"}}),
           tree={"net":{"$op":"fixed_decimal","args":[{"$op":"subtract","args":["price","credit"]}],
                        "options":{"digits":2}}})
    q="Record 130 less a credit of 41, to two decimal places."
    a,o,t = compile_example(b,q)
    assert a["arguments"] == {"net":"89.00"} and o["fields"]["/net"]["labels"]==["E3","E4"]
    assert set(writing_packet(t))=={"id","tool","scenario","sources","intent","style"}
    assert set(review_packet(t,q))=={"id","tool","query"}
    assert not {"tree","leaves","operations","sources"}.intersection(a)
