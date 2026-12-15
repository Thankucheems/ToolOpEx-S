"""Pinned official BFCL checker, single given Python function and one user turn only."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import sys
import types
import zipfile
import urllib.request

from training_corpus import ROOT,BASE,write_ordered
from inventory import norm
from opex_v2.io import rows,digest,save,load,fingerprint
from opex_v2.schema import parse,schema
from opex_v2.encoding import Codec

VERSION="2026.3.23"
SHA="3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"
WHEEL=ROOT/".local/opex_v2/bfcl_cache"/f"bfcl_eval-{VERSION}-py3-none-any.whl"
CATEGORIES=("simple_python","live_simple")
MEMBER="bfcl_eval/eval_checker/ast_eval/ast_checker.py"
DEST=BASE/"external"/"bfcl_v4"


def wheel():
    if not WHEEL.exists():
        url=f"https://pypi.org/pypi/bfcl-eval/{VERSION}/json"
        release=json.load(urllib.request.urlopen(url,timeout=45))
        src=next(f for f in release["urls"] if f["filename"]==WHEEL.name)
        if src["digests"]["sha256"]!=SHA:raise ValueError("unexpected wheel")
        data=urllib.request.urlopen(src["url"],timeout=180).read()
        if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError("checksum")
        WHEEL.parent.mkdir(parents=True,exist_ok=True)
        with WHEEL.open("xb") as f:f.write(data)
    if digest(WHEEL)!=SHA:raise ValueError("checksum")
    return zipfile.ZipFile(WHEEL)


def path(cat,answer=False):
    assert cat in CATEGORIES
    return "bfcl_eval/data/"+("possible_answer/" if answer else "")+f"BFCL_v4_{cat}.json"


def official():
    # Dedicated local scoring process only. No model handlers or cloud clients.
    # The BFCL simple checker consults MODEL_CONFIG_MAPPING solely for the spelling
    # of dotted function names. V2 returns the supplied function name unchanged.
    with wheel() as z:
        if z.read(MEMBER).count(b"MODEL_CONFIG_MAPPING")!=2:raise ValueError("checker dependency changed")
    if "bfcl_eval" in sys.modules:raise RuntimeError("use a fresh process")
    sys.path.insert(0,str(WHEEL))
    module=types.ModuleType("bfcl_eval.constants.model_config")
    module.MODEL_CONFIG_MAPPING={"ToolOpExV2":types.SimpleNamespace(underscore_to_dot=False)}
    sys.modules[module.__name__]=module
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker,Language
    assert str(WHEEL) in sys.modules[ast_checker.__module__].__file__
    def check(function,possible,cat,raw,capped):
        if capped:return dict(valid=False,error_type="capped")
        try:
            parse(raw)
            args=json.loads(raw)
            json.dumps(args,allow_nan=False)
        except (ValueError,OverflowError,RecursionError):
            return dict(valid=False,error_type="invalid_object")
        return ast_checker(function,[{function[0]["name"]:args}],possible,Language.PYTHON,cat,"ToolOpExV2")
    return check


def smoke():
    run=official()
    f=[dict(name="store.measure",parameters=dict(type="dict",properties={"value":{"type":"integer"}},required=["value"]))]
    g=[{"store.measure":{"value":[14]}}]
    for text,capped,good in [('{"value":14}',False,True),('{"value":15}',False,False),
        ('{"value":14}',True,False),('{}',False,False),('{"value":14} ok',False,False),
        ('{"value":1,"value":14}',False,False)]:
        assert run(f,g,"simple_python",text,capped)["valid"]==good
    return 6


def input_record(r):
    q=r["question"]
    if len(r["function"])!=1 or len(q)!=1 or len(q[0])!=1 or q[0][0]["role"]!="user":
        return None
    tool=r["function"][0]
    params=tool["parameters"]
    assert params["type"]=="dict" and "properties" in params
    properties={}
    for k,s in params["properties"].items():
        # Scalar choices on an array are not a valid JSON Schema array enum.
        # Keep the literal candidate list visible without imposing element semantics.
        if s.get("type")=="array" and s.get("enum") and all(isinstance(a,str) for a in s["enum"]):
            s=dict(s)
            s["description"]=s.get("description","")+" Declared enum: "+json.dumps(s.pop("enum"),ensure_ascii=False)
        properties[k]=s
    return dict(id=r["id"],query=q[0][0]["content"],tool={**tool,"parameters":{
        **params,"type":"object","properties":properties}})


def register():
    known={norm(r["query"]) for p in ("natural/TRAIN","synthetic/TRAIN","natural/CALIB") for r in rows(BASE/p/"examples.jsonl")}
    meta={}
    docs={}
    records=[]
    excluded=[]
    count=smoke()
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    with wheel() as archive:
        for file in [MEMBER,*[path(cat,ans) for cat in CATEGORIES for ans in (False,True)]]:
            docs[file]=hashlib.sha256(archive.read(file)).hexdigest()
        for cat in CATEGORIES:
            stats=Counter()
            warnings=Counter()
            maximum=0
            for line in archive.read(path(cat)).splitlines():
                if not line.strip():continue
                r=json.loads(line)
                stats["original"]+=1
                x=input_record(r)
                if x is None:
                    excluded.append(dict(id=r["id"],reason="not exactly one given function and one user message"))
                    stats["excluded"]+=1
                    continue
                if norm(x["query"]) in known:stats["request_overlap"]+=1
                if x["tool"]["parameters"]["properties"]!=r["function"][0]["parameters"]["properties"]:
                    stats["array_enum_description_only"]+=1
                p=codec.prompt(x["tool"],x["query"])
                maximum=max(maximum,len(p.ids))
                if p.warnings:stats["with_warnings"]+=1
                warnings.update(w[1] for w in p.warnings)
                stats["included"]+=1
                records.append(x)
            meta[cat]=dict(counts=stats,warnings=warnings,max_prompt=maximum)
    assert len(records)==len({x["id"] for x in records})==647
    DEST.mkdir(parents=True,exist_ok=False)
    write_ordered(DEST/"inputs.jsonl",records)
    save(DEST/"excluded.jsonl",excluded,lines=True)
    save(DEST/"MANIFEST.json",dict(version=VERSION,wheel=SHA,source=f"https://pypi.org/project/bfcl-eval/{VERSION}/",
        files=docs,inputs=digest(DEST/"inputs.jsonl"),excluded=digest(DEST/"excluded.jsonl"),
        categories=meta,checker_tests=count,script=digest(__file__),
        task="one supplied Python function. Generate arguments only. Original name reattached once. Official AST checker on complete objects. Capped or invalid output is wrong. No leaderboard claim."))
    print(meta,count)


if __name__=="__main__":register()
