"""Offline P6 panel grammar. Typed facts and minimal pairs, no model-side program."""
from datetime import date,timedelta
from collections import defaultdict
from string import Formatter
import random
import re

from .panel_scenarios import panel_tool,scenario
from .io import fingerprint
from .pilot import op,NAMES,tags
from .language import CHOICE,FORMAT
from .blueprints import execute

SLOTS={
    "amount":"x y","letter":"tag casing","day":"when fmt","percent":"pct","notify":"job",
    "role":"left a right b","direction":"x y","swap":"left a right b","omit":"tag a",
    "exact":"tag old","raw":"x y","verbatim":"text","owner":"job","staff":"job","public":"job",
    "total":"x y","product":"x y","length":"measure x","floor":"x y",
    "join":"tag old sep","fixed":"x","detail":"tag old x y z","contactcase":"left a right b casing",
    "price":"x y","threshold":"x y z","units":"x y z","caps":"tag old sep",
    "split":"x y z","trim":"measure x y","audience":"intent word tag","lower":"tag old sep"}
PAIRED=set("amount letter day percent notify role direction swap omit threshold units caps split trim audience lower".split())
CHAIN={"CALIB":["threshold"],"DEV":["units","caps"],"ANALYSIS":["split"],"CONFIRM":["trim","audience","lower"]}
BASE=set(SLOTS)-{v for l in CHAIN.values() for v in l}
ATOMIC=(("exact","raw","verbatim","role"),("owner","staff","public","notify"),
        ("total","product","length","floor"),("join","fixed","letter","day","percent"))
CF=("amount","letter","day","percent","notify")
BIND=("role","direction","swap","omit")
ACCESS={"owner":"the owner alone","staff":"staff only","public":"everyone"}
LAST="Reed Evans Xu Tran Park Novak Kim Sousa Patel Rana Diaz Costa Taylor Zhang Chen Flores Kaur Ahmad Chung Lee Bell Brown".split()


def read_bank(folder,part):
    bank=defaultdict(list)
    for i,line in enumerate((folder/"patterns.tsv").read_text("utf-8-sig").splitlines(),1):
        kind,phrase=line.split("\t")
        slots={x for _,x,_,_ in Formatter().parse(phrase) if x}
        required=set(SLOTS[kind].split())
        if required-slots or slots-required-{"job"} or len(CHOICE.findall(phrase))!=int(kind in PAIRED):
            raise ValueError((part,i,kind,"invalid slots or alternatives"))
        if not phrase.endswith((".","?","!")):raise ValueError((part,i,"termination"))
        bank[kind].append(phrase)
    assert set(bank)==BASE|set(CHAIN[part])
    assert all(len(set(v))==len(v)==2 for v in bank.values())
    return dict(bank)


def fact_values(kind,ctx,access,rng,bounds):
    low,high=bounds
    x=rng.randint(max(low,65),high)
    y=rng.randint(11,57)
    z=rng.randint(2,10)
    if kind=="floor" and rng.randrange(2):y=x+rng.randint(1,15)
    if kind=="threshold":z=x+rng.randint(1,y-1)
    if kind=="product":y=rng.randint(2,24)
    if kind=="split":z=rng.choice([2,4,5,10])
    a,b=rng.sample(NAMES,2)
    a+=" "+rng.choice(LAST)
    b+=" "+rng.choice(LAST)
    target=rng.choice(list(ACCESS))
    tag=tags(rng)
    old=tags(rng)
    when=date(2023,1,1)+timedelta(days=rng.randrange(4700))
    fmt=rng.choice(list(FORMAT))
    text=rng.choice(["Check in with ","Return to ","Cleared by ","Hold for "])+a+rng.choice(
        [" #"," / "," • "," + "])+tag
    vals=dict(**ctx,x=x,y=y,z=z,pct=rng.randint(1,98),tag=tag,old=old,text=text,a=a,b=b,
        casing=rng.choice(["uppercase","lowercase"]),when=when.strftime("%B %d, %Y"),
        fmt=FORMAT[fmt],intent=ACCESS[target],word=rng.choice([v for k,v in access.items() if k!=target]),
        sep=rng.choice(["-","/",":","+","_"]))
    return {k:vals[k] for k in set(SLOTS[kind].split())|{"job"}}


def bind(kind,v,side,keys,access,prefix):
    src={prefix+k:w for k,w in v.items()}
    ref=lambda key:prefix+key
    cp=lambda key:op("copy",ref(key))
    x,y,z=map(ref,"xyz")
    tag,old=ref("tag"),ref("old")
    add=lambda a,b:op("add",a,b)
    sub=lambda a,b:op("subtract",a,b)
    times=lambda a,b:op("multiply",a,b)
    dec=lambda a:op("fixed_decimal",a,digits=2)
    scale=lambda a:op("unit_scale",a,source="m",target="cm")
    fee=lambda a:op("lower_bound",a,z)
    join=lambda a,b:op("join",a,b,sep=v.get("sep","/"))
    def mapping():
        return op("enum_map",ref("intent"),map={ACCESS[k]:access[k] for k in ACCESS},enum=list(access.values()))
    if kind in ("role","contactcase","swap"):
        src[ref("people")]=[dict(role=v[k],value=v[n]) for k,n in (("left","a"),("right","b"))]
        def pick(right):return op("select_role",ref("people"),role=v["right" if right else "left"])
    if kind=="amount":t={"amount":cp("x") if side else sub(x,y)}
    elif kind=="letter":t={"ref":cp("tag") if side else op(v["casing"],tag)}
    elif kind=="day":
        fmt=next(key for key,value in FORMAT.items() if value==v["fmt"])
        t={"day":cp("when") if side else op("date_format",ref("when"),source="long",target=fmt)}
    elif kind=="percent":t={"amount":cp("pct") if side else op("percent_decimal",ref("pct"))}
    elif kind=="notify":
        src[ref("decision")]="deny" if side else "affirm"
        t={"notice":op("boolean",ref("decision"))}
    elif kind=="role":t={"contact":pick(side)}
    elif kind=="direction":t={"amount":sub(x,y) if side else sub(y,x)}
    elif kind=="swap":t={"contact":pick(side),"caption":pick(not side)}
    elif kind=="omit":
        t={"ref":cp("tag")}
        if not side:t["contact"]=cp("a")
    elif kind=="exact":t={"ref":cp("tag")}
    elif kind=="raw":t={"amount":cp("x")}
    elif kind=="verbatim":t={"caption":cp("text")}
    elif kind in ACCESS:
        src[ref("intent")]=ACCESS[kind]
        t={"access":mapping()}
    elif kind=="total":t={"amount":add(x,y)}
    elif kind=="product":t={"amount":times(x,y)}
    elif kind=="length":t={"amount":op("unit_scale",x,source="cm",target="m")}
    elif kind=="floor":t={"amount":op("lower_bound",x,y)}
    elif kind=="join":t={"ref":join(tag,old)}
    elif kind=="fixed":t={"caption":dec(x)}
    elif kind=="price":t={"caption":dec(add(x,y))}
    elif kind=="detail":
        t={"charges":[dict(line=cp("tag"),cost=add(x,y)),dict(line=cp("old"),cost=cp("z"))]}
    elif kind=="contactcase":t={"contact":op(v["casing"],pick(False))}
    elif kind=="threshold":t={"caption":dec(add(fee(x),y) if side else fee(add(x,y)))}
    elif kind=="units":t={"caption":dec(sub(times(x,z),y) if side else times(sub(x,y),z))}
    elif kind=="split":t={"caption":dec(add(op("divide",x,z),y) if side else op("divide",add(x,y),z))}
    elif kind=="trim":t={"caption":dec(sub(scale(x),y) if side else scale(sub(x,y)))}
    elif kind=="caps":
        t={"caption":op("uppercase",join(tag,old)) if side else join(op("uppercase",tag),old)}
    elif kind=="lower":
        t={"caption":join(op("lowercase",tag),old) if side else op("lowercase",join(tag,old))}
    elif kind=="audience":
        t={"caption":join(ref("word") if side else mapping(),tag)}
    else:raise KeyError(kind)
    return src,{keys[k]:value for k,value in t.items()}


def plan(part,panel,i,rng):
    if panel in ("Atomic","Identity"):
        choices=ATOMIC[i%4]
        k=choices[(i//4)%len(choices)]
        return [k],False
    if panel=="Counterfactual":return [CF[i%len(CF)]],True
    if panel=="Binding":return [BIND[i%len(BIND)]],True
    if panel=="Composition":
        if i%2==0:return [CHAIN[part][i//2%len(CHAIN[part])]],True
        choices=[["role","total"],["exact","notify"],["raw","day"],["letter","staff"],
                 ["price","notify"],["contactcase","product"],["join","public"],["owner","length"]]
        return choices[i//2%len(choices)],False
    if panel=="Mixed":
        choices=[["exact","notify","price"],["role","percent","letter","staff"],
                 ["detail","day","notify"],["contactcase","total","owner","day"],
                 ["exact","length","notify","verbatim","public"],["day","price","role"],
                 ["detail","join","contactcase","staff"],["notify","floor","role","verbatim"]]
        return choices[i%len(choices)],False
    raise KeyError(panel)
