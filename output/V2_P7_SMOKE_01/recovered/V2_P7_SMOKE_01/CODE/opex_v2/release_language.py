"""TRAIN text revision following the second pilot. Never used at decoding."""
import random
import re
from string import Formatter

from .blueprints import execute
from .io import fingerprint
from .language import CHOICE,MEANING
from .pilot import op,tags,NAMES
from .scenarios import make_tool,context

RATE=[
    "The rate is {pct}%. Put it [[as a decimal fraction of one|in points out of a hundred]] in {number}.",
    "Enter {pct}% in {number} [[on a zero to one scale|on a zero to 100 scale]].",
    "A {pct}% rate applies. Fill {number} [[as a proportion of one|without the percent sign]].",
    "Set {number} to the rate on a scale of [[0 to 1|0 to 100]]. The rate is {pct}%.",
    "Could you put the rate of {pct}% in {number} [[as a fraction of one|as points out of 100]]?",
    "Please enter our {pct}% rate in {number} [[on the unit interval|on the 0 to 100 scale]]."]
CONTEXT=[
    'Following up on support ticket "{ticket}". ',
    'This is for the {record} we discussed with {person}. ',
    'I have the {record} open now. ',
    'A follow-up from {person} on file "{ticket}". ',
    'On the {record} from batch {batch}, ',
    'Regarding our {record} from the {shift} shift, ',
    'My worksheet is marked "{ticket}". ',
    'One change request from {person} for this {record}. ',
    'I am working through batch {batch} for {sector}. ',
    'This is about the {record} in folder "{ticket}". ',
    'From the {shift} team at desk {batch}, ',
    'The subject of the email was "{subject} / {ticket}". ',
    'Our {record} appears on page {batch} of the report. ',
    'This is for the {record} in the file {person} sent over. ',
    'The checklist in front of me says "{subject} / {ticket}". ',
    'I am looking at the {record} we reviewed on {weekday}. ']


def clear_context(pattern):
    # A standalone identifier could be read as an update. Strip it from intent clauses.
    p=re.sub(r'^(?:Ref|The case reference is) "\{tag\}"\. ','',pattern)
    p=re.sub(r'^For (?:reference )?"\{tag\}", ','',p)
    p=re.sub(r' (?:Reference:?|The reference is) "\{tag\}"\.$','',p)
    p=p.replace(', reference "{tag}"','').replace(' for "{tag}"','')
    if "{tag}" in p:raise ValueError(p)
    return p[0].upper()+p[1:]


def make_prefix(rng,ctx,used,force):
    if not force and rng.random()<.34:return "",{},None
    contexts=list(range(len(CONTEXT)))
    i=rng.choice(contexts)
    p=CONTEXT[i]
    values=dict(**ctx,ticket=tags(rng),batch=rng.randint(11,399),
        person=rng.choice([s for s in NAMES if s not in used]),shift=rng.choice(["morning","evening","night"]),
        weekday=rng.choice("Monday Tuesday Wednesday Thursday Friday".split()),
        subject=rng.choice(["Refund review","Date conversion","Unit totals","Sorting notes","Copy request","Case change"]))
    return p.format(**values),{k:values[k] for _,k,_,_ in Formatter().parse(p) if k},i


def chain(b,ctx,keys,variant,rng):
    """Three-operation leaf. Keep role binding distinct from simply using operands."""
    text=keys["text"]
    style=rng.randrange(3)
    x,y,z=rng.randint(51,206),rng.randint(11,50),rng.randint(2,8)
    if variant=="rolefee":
        x,y,z=rng.randint(80,399),rng.randint(40,79),rng.randint(11,39)
        if x-z==y:z=12 if z!=12 else 11
        people=[dict(role=ctx[k],value=v) for k,v in [("left",x),("right",y)]]
        rng.shuffle(people)
        target=rng.choice([ctx["left"],ctx["right"]])
        src=dict(people=people,credit=z)
        selected=op("select_role","people",role=target)
        calc=op("subtract",selected,"credit")
        a,c=[f"the {e['role']} owes {e['value']}" for e in people]
        phrase=[
            f"Before credits, {a} and {c}. Record what the {target} owes after a credit of {z}",
            f"On this bill, {a} and {c}. Take {z} off the {target}'s bill and enter their remaining balance",
            f"I have two balances here, {a} and {c}. Log the {target}'s balance less a credit of {z}"][style]
    elif variant=="percent":
        p=rng.choice([5,10,12,15,18,20,25,30,35,40,45,50,60,75,80])
        src=dict(price=x,points=p)
        calc=op("divide",op("multiply","price","points"),{"constant":100})
        phrase=[f"The fee is {p}% of {x}. Enter the fee itself in {keys['number']}.",
            f"Set {keys['number']} to the discount amount on {x} at {p}% off.",
            f"The base cost is {x} and tax is {p}%. Put just the tax amount in {keys['number']}."][style]
    elif variant in ("perunit","once"):
        src=dict(base=x,fee=y,units=z)
        if variant=="perunit":
            calc=op("multiply",op("add","base","fee"),"units")
            qualifier="per unit"
        else:
            calc=op("add","base",op("multiply","fee","units"))
            qualifier="for the entire order"
        phrase=[
            f"We need {z} units. There is a base charge of {x} {qualifier} plus a fee of {y} per unit. Put the total",
            f"A fee of {y} per unit is on top of {x} {qualifier}. Enter the full price for {z} units",
            f"For {z} units at {y} each, there is also a charge of {x} {qualifier}. Write the total cost"][style]
    else:raise KeyError(variant)
    if variant=="percent":tree={keys["number"]:calc}
    else:
        tree={text:op("fixed_decimal",calc,digits=2)}
        phrase+=f" in {text}"+rng.choice([", just the number to two decimal places.",
            " with two digits after the decimal point and no currency symbol.",
            " as a plain amount with exactly two decimal places."])
    b.update(sources=src,tree=tree,origins=[dict(kind=variant,choice=0,template=f"r.{variant}.{style}")])
    return phrase


def revise(b,patterns,variant,attempt):
    line=b["lineage"]
    rng=random.Random(fingerprint(["release.1",line["source_group"],attempt]))
    ctx=context(b["scenario"])
    tool,keys=make_tool(b["scenario"],line["tool_version"])
    assert tool==b["tool"]
    parts=[]
    if variant:parts=[chain(b,ctx,keys,variant,rng)]
    else:
        for j,origin in enumerate(b["origins"]):
            loc,kind,side=origin["template"],origin["kind"],origin["choice"]
            root=f"s{j}_"
            if kind in MEANING or kind=="alert":
                del b["sources"][root+"tag"]
            if kind=="join":
                b["sources"][root+"tag"]=b["sources"][root+"tag"].replace(" ","_")
            vals={k[len(root):]:str(v).lower() if isinstance(v,bool) else v for k,v in b["sources"].items()
                  if k.startswith(root)}
            p=patterns[loc]
            if kind in MEANING or kind=="alert":p=clear_context(p)
            if kind=="rate":p=RATE["abc".index(loc[0])*2+int(loc.split(".")[1])-7]
            if kind=="case":
                p=p.replace("original verbatim]]","original version]]")
            if kind=="role" and loc=="b.12":
                p="The {right} is {b}. The {left} is {a}. File the name of the [[{left}|{right}]] under {text}."
            if kind=="initials" and loc=="b.64":
                p="The {right} is {b}. The {left} is {a}. Fill {text} with the name of the {left} in {casing}."
            p=CHOICE.sub(lambda m:m.group(1+side),p)
            if j>0:p=re.sub(r"^For this \{record\}, ","",p)
            phrase=p.format(**{**ctx,**keys,**vals})
            parts.append(phrase[0].upper()+phrase[1:])
    main=" ".join(parts)
    prefix,background,context_id=make_prefix(rng,ctx,main,attempt>0)
    if prefix.endswith(", ") and not main.startswith("I "):
        main=main[0].lower()+main[1:]
    elif prefix.endswith(", "):prefix=prefix[:-2]+". "
    q=prefix+main
    parents=[o["template"] for o in b["origins"]]
    uid=fingerprint(["train.v3",line["source_group"],q])[:24]
    b.update(query=q,background=background,id=uid)
    _,leaves=execute(b)
    line.update(id=uid,combination=[[s["op"] for s in v["steps"]] for v in leaves.values()],
        parent_ids=["TRAIN.language."+p for p in parents]+(
            [f"TRAIN.context.{context_id}"] if prefix else []),template_id="TRAIN."+"+".join(sorted(parents)),
        context_id=context_id)
    return b
