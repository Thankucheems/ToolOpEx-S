"""Offline typed utterances. No generation or operation code belongs in inference."""
from collections import Counter,defaultdict
from datetime import date,timedelta
import re
from string import Formatter

from .blueprints import execute
from .pilot import NAMES,op,tags
from .scenarios import SETTING,context

PAIRS="refund case calendar rate alert role omit".split()
SLOTS={
    "refund":"x y number","case":"tag code casing","calendar":"when date fmt","rate":"pct number",
    "alert":"notice tag","role":"left right a b text","omit":"tag code text note",
    "literal":"tag code","quantity":"x units number y","memo":"note old text",
    "verbatim":"word mode","bit":"truth notice","sum":"x y number","times":"x y number",
    "share":"x y number","diff":"x y number","floor":"x y number","length":"measure x number",
    "join":"tag old sep code","fixed":"x text","totaltext":"x y text",
    "initials":"left a right b text casing","nettext":"x y z text","lines":"rows tag old x y z",
    **{k:"mode tag" for k in SETTING.values()}}
CHOICE=re.compile(r"\[\[([^|\]]+)\|([^|\]]+)\]\]")
FORMAT={"iso":"YYYY-MM-DD","dmy":"DD/MM/YYYY","compact":"YYYYMMDD","mdy":"MM/DD/YYYY"}
MEANING={v:k for k,v in SETTING.items()}


def templates(folder):
    bank=defaultdict(list)
    seen=set()
    for file in sorted(folder.glob("*.tsv")):
        counts=Counter()
        for i,line in enumerate(file.read_text("utf-8-sig").splitlines(),1):
            key,prompt=line.split("\t")
            slots={x for _,x,_,_ in Formatter().parse(prompt) if x}
            loc=f"{file.stem}.{i}"
            missing=set(SLOTS[key].split())^(slots-{"record"})
            if missing or len(CHOICE.findall(prompt))!=int(key in PAIRS) or prompt in seen:
                raise ValueError((loc,key,missing,prompt))
            seen.add(prompt)
            counts[key]+=1
            bank[key].append((loc,prompt))
        if set(counts)!=set(SLOTS) or set(counts.values())!={2}:
            raise ValueError((file,counts))
    return dict(bank)


def literal(rng):
    return rng.choice(["Q/","id#","rm-","v2:","Ø.","a&","B+","x_","Nu ","Ké/"])+(
        str(rng.randrange(0,1000)).zfill(4))+rng.choice([".a","-B","/Q","mX","~p","_t"])


def message(rng):
    person=rng.choice(NAMES)
    action=rng.choice(["Hold for","Run past","Release to","Review with","Check with","Approved by"])
    return f"{action} {person}"+rng.choice([" / "," — "," #"," @ "," :: "])+literal(rng)


def facts(domain,rng,kind,tag=None):
    ctx=context(domain)
    a,b=rng.sample(NAMES,2)
    x,y=rng.randint(45,399),rng.randint(11,44)
    if kind in ("floor","sum","totaltext","lines","nettext") and rng.randrange(2):x,y=y,x
    if kind=="share":
        y=rng.randint(2,12)
        x=y*rng.randint(11,399//y)
    if kind=="times":y=rng.randint(2,22)
    if kind=="length" and x%100==0:x-=1
    z=rng.randint(2,40)
    if z in (x,y) or x+y-z in (x,y,z):z=1
    when=date(2024,1,1)+timedelta(days=rng.randrange(3650))
    fmt=rng.choice(list(FORMAT))
    tag=tag or (literal(rng) if kind!="case" and rng.randrange(2) else tags(rng))
    old=tags(rng)
    if tag==old:old=literal(rng)
    note=message(rng)
    if kind=="memo":
        note+=rng.choice([". Copy filed at ",". Review scheduled for ",". Check batch "])+tags(rng)
        note+=rng.choice([" before closing"," after approval"," once confirmed"," if requested"])
        old=message(rng)
    return dict(**ctx,x=x,y=y,z=z,tag=tag,old=old,note=note,
        sep=rng.choice(["/","+","-","_",":"]),pct=rng.randint(1,97),
        word=rng.choice(list(MEANING)),truth=rng.choice(["true","false"]),
        a=a,b=b,when=when.strftime("%B %d, %Y"),fmt=FORMAT[fmt],
        casing=rng.choice(["uppercase","lowercase"]))


def bind(kind,side,values,keys,prefix=""):
    """Translate one independent request to its original typed sources and expression."""
    v=values
    src={prefix+k:v[k] for k in SLOTS[kind].split() if k not in keys}
    def add(key,value):
        src[prefix+key]=value
        return prefix+key
    ref=lambda s:prefix+s
    copy=lambda s:op("copy",ref(s))
    two=lambda action:op(action,ref("x"),ref("y"))
    dec=lambda node:op("fixed_decimal",node,digits=2)
    out={}
    if kind=="refund":out["number"]=two("subtract") if not side else copy("x")
    elif kind=="case":out["code"]=op(v["casing"],ref("tag")) if not side else copy("tag")
    elif kind=="calendar":
        fmt=next(k for k,w in FORMAT.items() if w==v["fmt"])
        out["date"]=op("date_format",ref("when"),source="long",target=fmt) if not side else copy("when")
    elif kind=="rate":out["number"]=op("percent_decimal",ref("pct")) if not side else copy("pct")
    elif kind=="alert":out["notice"]=op("boolean",add("decision","deny" if side else "affirm"))
    elif kind in ("role","initials"):
        people=[dict(role=v[k],value=v[p]) for k,p in (("left","a"),("right","b"))]
        name=op("select_role",add("people",people),role=v["right" if side else "left"])
        out["text"]=name if kind=="role" else op(v["casing"],name)
    elif kind=="omit":
        out["code"]=copy("tag")
        if not side:out["text"]=copy("note")
    elif kind=="literal":out["code"]=copy("tag")
    elif kind=="quantity":out["number"]=copy("x")
    elif kind=="memo":out["text"]=copy("note")
    elif kind=="verbatim":out["mode"]=copy("word")
    elif kind=="bit":
        add("truth",v["truth"]=="true")
        out["notice"]=copy("truth")
    elif kind in MEANING:
        out["mode"]=op("enum_map",add("intent",MEANING[kind]),map=SETTING,enum=list(MEANING))
    elif kind in ("sum","times","share","diff","floor"):
        out["number"]=two(dict(sum="add",times="multiply",share="divide",diff="subtract",floor="lower_bound")[kind])
    elif kind=="length":out["number"]=op("unit_scale",ref("x"),source="cm",target="m")
    elif kind=="join":out["code"]=op("join",ref("tag"),ref("old"),sep=v["sep"])
    elif kind=="fixed":out["text"]=dec(ref("x"))
    elif kind=="totaltext":out["text"]=dec(two("add"))
    elif kind=="nettext":out["text"]=dec(op("subtract",two("add"),ref("z")))
    elif kind=="lines":
        out["rows"]=[dict(ref=copy("tag"),amount=two("add")),dict(ref=copy("old"),amount=copy("z"))]
    else:raise KeyError(kind)
    return src,{keys[k]:node for k,node in out.items()}


def instantiate(domain,tool,keys,clauses,paired,rng):
    clauses=list(clauses)
    if len(clauses)>1:rng.shuffle(clauses)
    tag=tags(rng) if any(kind=="case" for kind,_,_ in clauses) else None
    rendered=[]
    for kind,side,(loc,pattern) in clauses:
        v=facts(domain,rng,kind,tag)
        if kind in MEANING or kind in ("literal","alert","case"):tag=v["tag"]
        rendered.append((kind,side,loc,pattern,v))
    out=[]
    for arm in ([0,1] if paired else [None]):
        tree,src,parts,origins={},{},[],[]
        for j,(kind,side,loc,pattern,v) in enumerate(rendered):
            choice=side if arm is None else arm
            phrase=CHOICE.sub(lambda m:m.group(1+choice),pattern)
            text=phrase.format(**{**v,**keys})
            if "[[" in text or "]]" in text or "\n" in text:raise ValueError(text)
            parts.append(text)
            s,t=bind(kind,choice,v,keys,f"s{j}_")
            if tree.keys() & t.keys():raise ValueError(clauses)
            tree.update(t)
            src.update(s)
            origins.append(dict(kind=kind,choice=choice,template=loc))
        b=dict(scenario=domain,tool=tool,sources=src,tree=tree,origins=origins)
        args,leaves=execute(b)
        query=" ".join(parts)
        out.append((b,query,args,leaves))
    if paired and (out[0][1]==out[1][1] or out[0][2]==out[1][2]):raise ValueError("degenerate pair")
    return out
