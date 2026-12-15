"""Additional row-level screens applied to all TRAIN from the natural review, never to CALIB."""
from decimal import Decimal
import re
from opex_v2.natural import NUMBER,PERCENT,numeric_matches,ISO
from opex_v2.schema import equal


def risks(r):
    q=r["query"]
    a=r["arguments"]
    if re.search(r"\bdescending\b",q,re.I) and re.search(r"\bascending\b",q,re.I):
        yield "opposing sort orders"
    if re.search(r"\bprevious (?:query|request|message)\b",q,re.I):
        yield "missing previous turn"
    if re.search(r"\brandom (?:day|date)\b",q,re.I):yield "arbitrary date"
    if "time" in a and re.search("km/h|km per hour|kilometers per hour",q,re.I) and "second" in q:
        yield "time unit conflict"
    for k,v in a.items():
        spec=r["tool"]["parameters"][k]
        desc=spec.get("description","").lower()
        if type(v)==str:
            if k in ("page_id","place_id") and v and not re.search(r"\d",v) and not re.search(
                    r"\b(?:id|identifier)\b[^.!?]{0,12}"+re.escape(v),q,re.I):
                yield "name supplied for ID"
            if v and v not in q and re.search(r"\b(?:api key|api_key|authentication|access token|api token|password|secret key)\b",desc):
                yield "missing authentication input"
            if re.match(r"\d{4}-\d\d-\d\d",v) and not re.search(r"\b(?:19|20)\d\d\b",q):
                yield "missing date anchor"
            if re.match(r"https?://",v,re.I) or k.endswith("domain"):
                core=re.sub("^https?://(?:www\\.)?","",v.casefold()).strip("/")
                if core not in q.casefold() and core not in desc:yield "external URL or domain"
            if k.endswith("ids") and "," in v and any(p.strip() not in q for p in v.split(",")):
                yield "unavailable ID list"
        elif type(v) in (float,int):
            if k=="offset" and "skip" in desc and re.search(rf"\b(?:from|at) (?:the )?{v}(?:th|st|rd|nd)\b",q,re.I):
                yield "ordinal and skipped count conflict"
            if re.search(r"\b(?:id|identifier)\b",desc) and not numeric_matches(v,q) and not (
                    equal(spec.get("default"),v) or re.search(r"\b"+re.escape(str(v))+r"\b",desc)):
                yield "unavailable numeric identifier"
    rates=a.get("inflation")
    if isinstance(rates,list) and rates:
        if len(rates)!=a.get("years"):yield "unclear annual coverage"
        nums={Decimal(m.group().replace(",","")) for m in NUMBER.finditer(q)}
        ps=[Decimal(m[1])/100 for m in PERCENT.finditer(q)]
        if all(v==0 for v in rates) and re.search(r"\bno inflation\b",q,re.I):
            return
        if any(Decimal(str(v)) not in nums.union(ps) for v in rates):
            yield "inflation values absent"
        elif len(set(rates))>1 and len(ps)>2 and len(ps)-1<len(rates) and not (
                re.search(r"(?:first|next|last|each|every|following|remaining|then|rest)\b.{0,20}years?",q,re.I)
                or all(Decimal(str(v)) in nums for v in rates)):
            yield "unexplained inflation extension"


def possible_chains(r):
    for path,v in r["example"]["arguments"].items():
        q=r["example"]["query"]
        if type(v)!=str or v in q:continue
        if re.fullmatch(r"-?\d+\.\d{2}",v):yield "two-place output"
        if "," in v:
            yield "nonliteral comma string"
            if v.upper()==v and v.lower()!=v:yield "uppercase with separator"
            if v.lower()==v and v.upper()!=v:yield "lowercase with separator"
            if re.fullmatch("[a-z]{2}(?:,[a-z]{2})+",v):yield "short codes joined"
