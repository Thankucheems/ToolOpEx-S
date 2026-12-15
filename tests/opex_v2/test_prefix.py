from pathlib import Path
import sys
import json
import pytest
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.schema import score, schema
from opex_v2.encoding import Codec, serialize
from opex_v2.prefix import Prefix, Invalid

TOOL = dict(name="save",required=["id"],parameters={
    "id":{"type":"string"},"count":{"type":"integer","default":1},
    "status":{"type":"string","enum":["ready","pending"]},
    "legs":{"type":"array","items":{"type":"object","required":["a/b"],
           "properties":{"a/b":{"type":"number"},"x~y":{"type":"boolean"}}}}})
SPEC = schema(TOOL)[0]
GOLD = {"id":"a🍀汉字\\\n\"","legs":[{"a/b":-0.14,"x~y":False},{"a/b":3}]}


def test_utf8_chunking_is_irrelevant_and_eos_state():
    buf = serialize(GOLD).encode()
    state = Prefix(SPEC)
    for i,byte in enumerate(buf):
        assert not state.complete
        state = state.advance(bytes([byte]))
        assert state.route() == Prefix(SPEC).advance(buf[:i+1]).route()
    assert state.complete and state.route()==(None,0)


@pytest.mark.parametrize("bad",[
    b'{}',b'{"id":"x","id"',b'{"x":2}',b'{"id":true}',b'{"id":"a","count":01}',
    b'{"id":"a","status":"rubbish"}',b'{"id":"a","legs":[{}]}',b'{"id":"a",}',
    b'{"id":"\\z"}',b'{"id":"\\ud800"}',b'{"id":"a"}xx',b'{"id":"\\u000g"}',
    b'{"id":"\xff"}',b'{"id":"a","legs":[{"a/b":-2e+}]}'])
def test_rejects_illegal_bytes_without_mutating_parent(bad):
    parent = Prefix(SPEC)
    with pytest.raises(Invalid):
        parent.advance(bad)
    assert parent.advance(b'{"id":"ok"}').complete


def test_starts_and_switches_at_prefix_boundaries():
    p = Prefix(SPEC).advance(b'{"id"')
    assert p.route()==(None,0)
    p = p.advance(b':')
    assert p.route()[0]=="/id"
    assert p.advance(b'"z", "legs":').route()==(None,0)
    assert p.advance(b'"z", "legs": [').route()==(None,0)
    assert p.advance(b'"z", "legs": [{"a/b": 2').route()[0]=="/legs/0/a~1b"
    assert p.advance(b'"z", "legs": [{"a/b": 2}, {"x~y":').route()[0]=="/legs/1/x~0y"
    assert p.advance(b'"z", "legs": [{"a/b": 2}, {"x~y":true,').route()==(None,0)
    assert p.advance(b'"z", "count":').route()[0]=="/count"


def test_semantics_are_narrow_and_complete_object_only():
    gold = {"id":"x"}
    assert score('{"id":"x","count":1}',gold,SPEC)["correct"]
    assert not score('{"id":"x","count":1}',gold,SPEC)["strict"]
    unknown = dict(SPEC)
    del unknown["required"]
    assert not score('{"id":"x","count":1}',gold,unknown)["correct"]
    for text in ('{"id":"x"} post','{"id":"x","id":"x"}','{"id":"x","count":true}',
                 '{"id":"x","count":"1"}','{"id":"x","count":NaN}','{"id":"x","x":3}'):
        assert not score(text,gold,SPEC)["correct"]
    assert not score(serialize(gold),gold,SPEC,capped=True)["correct"]
    assert score("{}",{},schema({"parameters":{}})[0])["correct"]


def test_real_tokenizer_field_spans_and_future_independence():
    folder = ROOT/".local/opex_v2/tokenizer"
    if not (folder/"tokenizer.json").exists():
        pytest.skip("requires the pinned local tokenizer")
    c = Codec(folder)
    p = c.prompt({**TOOL,"description":"保存 🍀"},"Upload these legs.")
    a,b = [c.answer(g) for g in (GOLD,{**GOLD,"legs":[{"a/b":99}]})]
    common = next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
    left,right = c.trajectory(p,a),c.trajectory(p,b)
    assert left[:common+1]==right[:common+1]
    assert any(path=="/legs/1/a~1b" and field=="/legs/*/a~1b" for path,field,_ in left)
    for key,(lo,hi) in p.spans.items():
        assert key.encode() in b"".join(c.pieces[i] for i in p.ids[lo:hi])
    with pytest.raises(ValueError):
        c.prompt(TOOL,"bad <|eot_id|>")
