"""Conservative offline evidence for the native training pool. Never observe DEV/TEST."""
import datetime as dt
from decimal import Decimal
import json
import re

from .schema import equal,pointer,valid

NUMBER=re.compile(r"(?<![\w.+-])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)")
DATE=re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
                r" +\d{1,2}(?:st|nd|rd|th)?,? +\d{4}\b",re.I)
PERCENT=re.compile(r"(?<![\w.+-])(-?\d+(?:\.\d+)?)\s*%")
ISO=re.compile(r"\d{4}-\d{2}-\d{2}")
EXTERNAL=re.compile(r"(?:^|_)(?:symbol|ticker|slug|id|code|lat|lon|lng|latitude|longitude)\d*$|(?:team|season|tournament|site|country|player|city|hotel|event|artist|league)id$",re.I)
RELATIVE=re.compile(r"\b(today|tomorrow|yesterday|this (?:week|month|year)|last|next|ago|current|recent|now)\b",re.I)
STOP=set("please could should which about where there these find using with what from your into would number return that available want need show then have first second given tool provide default optional value including this true false input list string integer float calculate specific used information function data query".split())


def terms(s):
    return {w.rstrip("s") for w in re.findall("[a-z]{4,}",s.lower()) if w not in STOP}


def leaves(x,path=""):
    if isinstance(x,(list,dict)) and x:
        for k,v in (enumerate(x) if isinstance(x,list) else x.items()):
            yield from leaves(v,pointer(path,k))
    else:yield path,x


def evidence(level,reason,op=None,match=None):
    source=[] if match is None else [dict(begin=match.start(),end=match.end(),text=match.group())]
    assert (level=="A")==bool(op)
    return dict(confidence=level,reason=reason,labels=[op] if op else [],sources=source,active=bool(op))


def string_matches(value,q):
    if not value.strip():return []
    pattern=(r"(?<!\w)" if value[0].isalnum() else "")+re.escape(value)+(r"(?!\w)" if value[-1].isalnum() else "")
    return list(re.finditer(pattern,q))


def numeric_matches(value,q):
    return [m for m in NUMBER.finditer(q) if Decimal(m.group().replace(",",""))==Decimal(str(value))]


def quoted(m,q):
    return (m.start()>0 and m.end()<len(q)
            and (q[m.start()-1],q[m.end()]) in [('"','"'),("'","'"),("“","”"),("‘","’"),("ˋ","ˋ"),("\x60","\x60")])


def date_value(m):
    s=re.sub(r"(?<=\d)(st|nd|rd|th)\b","",m.group().replace(",",""),flags=re.I)
    try:return dt.datetime.strptime(s,"%B %d %Y").date().isoformat()
    except ValueError:return None


def classify(key,v,spec,q,args):
    desc=spec.get("description","").lower()
    default="default" in spec and equal(spec["default"],v) and valid(v,spec)
    sole=len(args)==1
    if type(v)==bool:
        if key=="descending" and "descending" in desc:
            ds=list(re.finditer(r"\b(?:ascending|descending)\b",q,re.I))
            if len(ds)==1 and not re.search(r"\b(no|not|avoid|never|without|instead)\b",q,re.I):
                if (ds[0].group().lower()=="descending")==v:return evidence("A","order intent","E2",ds[0])
                return evidence("C","order contradiction")
        if key=="include_humans" and "human" in desc:
            negative=re.search(r"\b(?:without|excluding|ignoring|disregarding|not considering)\b[^,.?!]{0,50}\bhuman\b",q,re.I)
            positive=re.search(r"\b(?:including|considering|accounting for|with|taking into account)\b[^,.?!]{0,50}\bhuman\b",q,re.I)
            if negative and not v:return evidence("A","human exclusion","E2",negative)
            if v and positive and not negative and not re.search(r"\b(?:ignore|not|no|exclude)\b",q,re.I):
                return evidence("A","human inclusion","E2",positive)
        return evidence("B","default" if default else "boolean unverified")
    if isinstance(v,str):
        hits=string_matches(v,q)
        if ISO.fullmatch(v) and not hits:
            dates=list(DATE.finditer(q))
            if (len(dates)==1 and date_value(dates[0])==v and
                re.search("yyyy-mm-dd|%y-%m-%d",desc) and not ISO.search(q)
                and not re.search(r"\b(?:before|after|since|until|between)\b",q,re.I)):
                return evidence("A","explicit calendar to ISO","E4",dates[0])
            boundary=re.search(r"\blast (?:day|date) of ([A-Za-z]+) ((?:19|20)\d\d)\b",q,re.I)
            if boundary and "yyyy-mm-dd" in desc:
                import calendar
                month=next((i for i,n in enumerate(calendar.month_name) if n.lower()==boundary[1].lower()),None)
                year=int(boundary[2])
                if month and dt.date(year,month,calendar.monthrange(year,month)[1]).isoformat()==v:
                    result=evidence("A","month boundary to ISO","E3",boundary)
                    result["labels"].append("E4")
                    return result
            if not dates and not re.search(r"\b(?:19|20)\d\d\b",q) and RELATIVE.search(q):
                return evidence("C","unanchored date")
        if len(hits)==1:
            m=hits[0]
            if quoted(m,q) and v.strip()==v and (sole or len(v)>=2):
                return evidence("A","literal quotation","E1",m)
            # Avoid treating a short language code, unquoted default, or one word of a
            # longer entity as a definite copy solely because it occurs in the request.
            if sole and len(v)>=4 and (re.fullmatch(r"https?://\S+|[^@\s]+@[^@\s]+|[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*",v)
                 or ISO.fullmatch(v)) and not (v.isdigit() and len(v)<5):
                return evidence("A","single identifier","E1",m)
            return evidence("B","literal plausible",match=m)
        if hits:return evidence("B","repeated literal")
        if default:return evidence("B","default")
        if not v.strip():return evidence("C","empty sentinel")
        if v.casefold() in q.casefold():return evidence("B","case or substring")
        if (EXTERNAL.search(key) or key.lower() in ("vin","uuid","uid","identifier")) and not re.search(r"country_code|language_code|locale",key):
            if v.lower() not in desc:return evidence("C","unseen entity code")
        return evidence("C","unresolved text")
    if type(v) in (int,float):
        hits=numeric_matches(v,q)
        if ("rate" in key and "decimal" in desc and re.search(r"rate|return|interest",q,re.I)):
            pc=list(PERCENT.finditer(q))
            if len(pc)==1 and Decimal(pc[0][1])/100==Decimal(str(v)) and not hits:
                return evidence("A","percentage to declared decimal","E4",pc[0])
        if key in ("start_year","end_year") and "1970 to 2020" in desc:
            decade=re.search(r"\b(80|90)s\b",q)
            if decade and args.get("start_year")==1900+int(decade[1]) and args.get("end_year")==1909+int(decade[1]):
                return evidence("A","decade boundary in declared range","E3",decade)
        if len(hits)==1:
            m=hits[0]
            role=terms(key+" "+desc.split("default")[0])
            nearby=q[max(m.start()-32,0):m.start()]+" "+q[m.end():m.end()+26]
            matches_role=bool(terms(nearby)&role)
            same=any(type(y) in (int,float) and y==v and k!=key for k,y in args.items())
            raw=m.group()
            percent=q[m.end():].lstrip().startswith("%")
            if not same and not default and "," not in raw and not percent and (
                (sole and len(list(NUMBER.finditer(q)))==1 and matches_role) or
                (matches_role and len(raw)>=2 and not re.search(r"[+*/^=]",q))):
                return evidence("A","literal and local role","E1",m)
            return evidence("B","number plausible",match=m)
        if hits:return evidence("B","repeated number")
        if default or ("default" in desc and re.search(r"\b"+re.escape(str(v))+r"\b",desc)):
            return evidence("B","default")
        if EXTERNAL.search(key):return evidence("C","unseen numeric entity")
        if "year" in key and v>=1900 and RELATIVE.search(q):return evidence("C","unanchored date")
        return evidence("C","unresolved number")
    return evidence("C","unknown scalar")


def annotate(r,spec):
    q,args=r["query"],r["arguments"]
    labels={}
    for k,v in args.items():
        child=spec["properties"][k]
        path=pointer("",k)
        if not isinstance(v,(list,dict)):
            labels[path]=classify(k,v,child,q,args)
            continue
        literal=json.dumps(v,ensure_ascii=False)
        hits=string_matches(literal,q)
        direct=(len(hits)==1 and isinstance(v,list) and len(v)>1 and
            all(type(z) in (int,float,str) for z in v) and len(args)==1 and
            re.search(r"array|list|sequence|numbers|values",k+" "+child.get("description",""),re.I))
        for p,z in leaves(v,path):
            if direct:labels[p]=evidence("A","ordered list literal","E1",hits[0])
            elif hits:labels[p]=evidence("B","container literal")
            else:labels[p]=evidence("C","container unverified")
    return labels
