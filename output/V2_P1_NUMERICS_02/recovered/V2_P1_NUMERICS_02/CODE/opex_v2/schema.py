"""Conservative normalization of xLAM parameter tables and explicit object schemas."""
import json
import math
import re
from decimal import Decimal

ALIASES = {"str":"string","float":"number","int":"integer","bool":"boolean",
           "dict":"object","list":"array","list[union[int, float]]":"array"}
TYPES = {"string","number","integer","boolean","object","array","null"}


def pointer(parent, key):
    return parent + "/" + str(key).replace("~","~0").replace("/","~1")


def normalize(spec, path="", warnings=None):
    warnings = [] if warnings is None else warnings
    raw = spec.get("type", "any")
    word = re.split(r",\s*(?:optional|default)\b", str(raw).casefold())[0].strip()
    typed = re.fullmatch(r"list\[(.+)\]", word)
    kind = "array" if typed else ALIASES.get(word, word)
    if kind not in TYPES:
        warnings.append([path,"unknown type",raw])
        kind = "any"
    dst = {"type":kind}
    for key in ("description","default","enum"):
        if key in spec:
            dst[key] = spec[key]
    if kind == "object" and "properties" in spec:
        dst["properties"] = {k:normalize(v,pointer(path,k),warnings)
                             for k,v in spec["properties"].items()}
        if "required" in spec and isinstance(spec["required"],list):
            if set(spec["required"]) - set(dst["properties"]):
                raise ValueError("unknown required property")
            dst["required"] = sorted(set(spec["required"]))
    if kind == "array":
        elem = spec.get("items")
        if typed and elem is None:
            name = typed[1]
            elem = {"type":"number" if name == "union[int, float]" else name}
        if isinstance(elem,dict):
            dst["items"] = normalize(elem, path+"/*", warnings)
        else:
            warnings.append([path,"untyped elements",raw])
    if "enum" in dst and (not isinstance(dst["enum"],list) or not dst["enum"] or
                          not all(valid(x,{k:v for k,v in dst.items() if k!="enum"}) for x in dst["enum"])):
        raise ValueError("unreachable or unsupported enum")
    if "default" in dst and not valid(dst["default"],dst):
        warnings.append([path,"invalid default",raw])
    for k in sorted(set(spec)-{"description","type","enum","default","required","properties","items"}):
        warnings.append([path,"unsupported keyword",k])
    return dst


def schema(tool):
    params = tool["parameters"]
    if params.get("type") == "object" and "properties" in params:
        raw = params
    else:
        raw = {"type":"object","properties":params}
        if isinstance(tool.get("required"),list):
            raw["required"] = tool["required"]
    warnings = []
    return normalize(raw,warnings=warnings), warnings


def numeric(x):
    return type(x) in (int,float,Decimal)


def equal(a, b, spec=None, strict=False):
    spec = spec or {}
    if not strict and numeric(a) and numeric(b):
        return Decimal(str(a)) == Decimal(str(b))
    if type(a) is not type(b):
        return False
    if isinstance(a,list):
        return len(a) == len(b) and all(equal(x,y,spec.get("items"),strict) for x,y in zip(a,b))
    if isinstance(a,dict):
        for k in a.keys() | b.keys():
            child = spec.get("properties",{}).get(k,{})
            if k not in a or k not in b:
                if (strict or "required" not in spec or k in spec["required"]
                        or "default" not in child or not valid(child["default"],child)
                        or not equal((a if k in a else b)[k],child["default"])):
                    return False
            elif not equal(a[k],b[k],child,strict):
                return False
        return True
    return a == b


def valid(x, spec):
    t = spec.get("type","any")
    if "enum" in spec and not any(equal(x,y) for y in spec["enum"]):
        return False
    if isinstance(x,dict):
        props = spec.get("properties")
        return (t in ("object","any") and set(spec.get("required",[])) <= x.keys()
                and (props is None or x.keys() <= props.keys())
                and all(valid(v,(props or {}).get(k,{})) for k,v in x.items()))
    if isinstance(x,list):
        return t in ("array","any") and all(valid(v,spec.get("items",{})) for v in x)
    if numeric(x):
        if isinstance(x,(float,Decimal)) and not math.isfinite(x):
            return False
        return t in ("number","any") or (t=="integer" and x == int(x))
    if isinstance(x,str):
        return t in ("string","any") and not re.search("[\ud800-\udfff]",x)
    return (x is None and t in ("null","any")) or (type(x) is bool and t in ("boolean","any"))


def unique(pairs):
    obj = dict(pairs)
    if len(obj)!=len(pairs):
        raise ValueError("duplicate key")
    return obj


def parse(text):
    def reject(x):
        raise ValueError(x)
    obj = json.loads(text,object_pairs_hook=unique,parse_constant=reject,parse_float=Decimal)
    if not isinstance(obj,dict) or not valid(obj,{}):
        raise ValueError("expected finite object")
    return obj


def score(text, gold, spec, *, capped=False):
    try:
        obj = parse(text)
    except (ValueError,RecursionError,OverflowError):
        return dict(json=False,schema=False,correct=False,strict=False,missing=sorted(gold),
                    extra=[],covered=0,correct_fields=0,gold_fields=len(gold),capped=capped)
    ok = valid(obj,spec)
    common = obj.keys() & gold.keys()
    # Decimal parsing preserves the distinction between integral and fractional JSON literals.
    strict_gold = json.loads(json.dumps(gold,allow_nan=False),parse_float=Decimal)
    return dict(json=True,schema=ok,correct=not capped and ok and equal(obj,gold,spec),
                strict=not capped and equal(obj,strict_gold,strict=True),
                missing=sorted(gold.keys()-obj.keys()),extra=sorted(obj.keys()-gold.keys()),
                covered=len(common),gold_fields=len(gold),capped=capped,
                correct_fields=sum(equal(obj[k],gold[k],spec.get("properties",{}).get(k))
                                   for k in common))
