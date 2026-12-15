"""TRAIN-only pilot plans. No confirmation examples in this module."""
from datetime import date,timedelta
import random
from .io import fingerprint
from .blueprints import execute

STYLES = ("short instruction","conversational","workplace note","indirect request",
          "context then action","action then context")
NAMES = ("Maya","Finn","Inez","Jules","Noor","Bruno","Sam","Nora","Pia","Leo","Cleo","Zain")


def op(name,*args,**options):
    return {"$op":name,"args":list(args),"options":options}


def field(t,desc,**metadata):
    return {"type":t,"description":desc,**metadata}


def scalar(t,desc,expr,**metadata):
    return {"entry":field(t,desc,**metadata)},{"entry":expr}


def tags(rng):
    s = "".join(rng.choices("ABCDEFGHJKLMNPQRTUVWXYZ",k=2))
    return s[0]+s[1].lower()+"-"+str(rng.randrange(100,999))+"/"+rng.choice("aBzX")


def values(rng):
    x=rng.randint(110,399)
    y=rng.randint(11,90)
    return x,y


def roles(rng):
    a,b=rng.sample(NAMES,2)
    people=[dict(role="sender",value=a),dict(role="recipient",value=b)]
    rng.shuffle(people)
    return {"people":people}


def item(domain,props,tree,src,intent,*,required=None):
    return dict(scenario=domain,tool=dict(name="save_"+domain+"_record",
        description="Save the requested details in the "+domain.replace("_"," ")+" log.",
        required=list(props) if required is None else required,parameters=props),
        sources=src,intent=intent,tree=tree)


def primitive(domain,k,i,rng):
    x,y = values(rng)
    def single(src,intent,*args,**kwargs):
        return item(domain,*scalar(*args,**kwargs),src,intent)
    if k==0:
        if i%4==1:
            role = rng.choice(["sender","recipient"])
            return single(roles(rng),"Log just the "+role+"'s name. Mention both parties and their roles.",
                "string","Name of the specified party.",op("select_role","people",role=role))
        if i%4==2:
            text = rng.choice(["Hold for ","Signed by ","Follow up with ","Check with "])+rng.choice(NAMES)+" / "+tags(rng)
            return single(dict(text=text,old_note=tags(rng)),"Log the current note verbatim. Mention the obsolete note as context.",
                "string","Note text exactly as specified.",op("copy","text"))
        if i%4==3:
            return single(dict(original=x,other=y),"Enter the original count. The other count belongs to a separate record.",
                "integer","Requested count.",op("copy","original"))
        return single(dict(code=tags(rng)),"Log the identifier exactly as supplied.",
            "string","Identifier text.",op("copy","code"))
    if k==1:
        if i%4==1:
            return single(dict(decision=rng.choice(["affirm","deny"])),
                "Set whether notifications are enabled. Express a clear decision in everyday language.",
                "boolean","True enables notifications, false silences them.",op("boolean","decision"))
        maps = [
            {"least expensive first":"cost_up","most expensive first":"cost_down",
             "most recent first":"time_down","oldest first":"time_up"},
            {"send without delay":"now","save without sending":"draft","discard the request":"drop"},
            {"only staff can see it":"internal","anyone can see it":"public","only I can see it":"private"},
            {"routine, no rush":"low","needs prompt attention":"high","ordinary turnaround":"normal"}]
        meanings = maps[i%4]
        options = list(meanings.values())
        rng.shuffle(options)
        return single(dict(preference=rng.choice(list(meanings))),"Convey this preference for the record naturally, avoiding enum codes.",
            "string","Choose the setting. "+". ".join(f"{v} means {k}" for k,v in meanings.items()),
            op("enum_map","preference",map=meanings,enum=options),enum=options)
    if k==2:
        mode = i%8
        if mode<4:
            name = ("add","subtract","multiply","divide")[mode]
            prompts = ("Log the combined quantity in two batches.",
                       "Log how many remain after removing the second quantity from the first.",
                       "Log total units for the given number of lots and units per lot.",
                       "Split the first quantity equally across the second number of groups. Log units per group.")
            if mode==3:
                y=rng.randrange(2,10)
                x=y*rng.randrange(6,44)
            if mode==2:
                x,y=rng.randrange(2,13),rng.randrange(11,45)
            return single(dict(first=x,second=y),prompts[mode],"number","Requested quantity.",op(name,"first","second"))
        if mode==4:
            return single(dict(base=x,percent=rng.choice([5,10,15,20,25])),
                "Log the fee itself, calculated as the given percentage of the base, excluding the base.",
                "number","Fee amount.",op("divide",op("multiply","base","percent"),{"constant":100}))
        if mode==5:
            return single(dict(first=x,second=y,third=rng.randint(2,14)),"Record the cumulative count over three shifts.",
                "number","Requested quantity.",op("add",op("add","first","second"),"third"))
        if mode==6:
            return single(dict(requested=y,minimum=rng.randint(45,99)),
                "Record the requested count, raised to the minimum if necessary.",
                "integer","Count after enforcing the stated minimum.",op("lower_bound","requested","minimum"))
        return single(dict(length_m=x),"Log the specified length in centimetres.",
            "number","Length in centimetres.",op("unit_scale","length_m",source="m",target="cm"))
    if i%4==0:
        return single(dict(day=(date(2024,1,1)+timedelta(rng.randint(0,1800))).isoformat()),
            "Record this date in the field's required format. Use a natural unambiguous date in the request.",
            "string","Calendar date as YYYYMMDD.",op("date_format","day",source="iso",target="compact"))
    if i%4==1:
        return single(dict(rate=y),"Record the stated percentage rate in the requested representation. Supply it only as a percentage.",
            "number","Rate as a decimal fraction.",op("percent_decimal","rate"))
    if i%4==2:
        mode=rng.choice(("lowercase","uppercase"))
        return single(dict(code=tags(rng)),"Save the code in "+mode+", retaining punctuation.",
            "string","Identifier in the form requested.",op(mode,"code"))
    return single(dict(left=tags(rng),right=tags(rng)), "Put the two codes into one entry in left-to-right order separated by a single colon.",
        "string","Combined identifier.",op("join","left","right",sep=":"))


def contrast(domain,k,i,rng):
    x,y = values(rng)
    def pair(src,desc,t,variants,optional=False):
        return [item(domain,{"entry":field(t,desc)},{} if expr is None else {"entry":expr},src,
                     intent,required=[] if optional else ["entry"]) for intent,expr in variants]
    if k==0:
        return pair(dict(initial=x,refund=y),"Amount requested for the log.","number",[
            ("Record the amount remaining after the refund.",op("subtract","initial","refund")),
            ("A separate service processes the refund. Give it the initial amount through the log.",op("copy","initial"))])
    if k==1:
        return pair(dict(code=tags(rng)),"Identifier in the requested form.","string",[
            ("Store the identifier in lowercase.",op("lowercase","code")),
            ("Lowercase is used elsewhere. Store the identifier exactly as supplied here.",op("copy","code"))])
    if k==2:
        return pair(dict(day=(date(2026,1,1)+timedelta(days=x)).isoformat()),"Date text as requested.","string",[
            ("Store this ISO date as YYYYMMDD.",op("date_format","day",source="iso",target="compact")),
            ("A report will convert to YYYYMMDD later. Store the supplied hyphenated ISO date now.",op("copy","day"))])
    if k==3:
        return pair(dict(rate=y),"Rate in the scale requested by the user.","number",[
            ("Supply a percent and request recording its fractional decimal form.",op("percent_decimal","rate")),
            ("Supply the same percent but request its numeric percent points, not its fractional form.",op("copy","rate"))])
    if k==4:
        ticket=tags(rng)
        return [item(domain,{"entry":field("boolean","Whether to send notifications.")},
            {"entry":op("boolean","intent")},{"ticket":ticket,"intent":choice},
            "Mention this ticket as context. Clearly "+choice+" sending notifications for it. Include no other settings.")
            for choice in ("affirm","deny")]
    if k==5:
        return pair(roles(rng),"Name of the designated participant.","string",[
            ("Mention both parties in fixed roles. Record only the "+r+"'s name.",op("select_role","people",role=r))
            for r in ("sender","recipient")])
    return pair(dict(note=tags(rng)),"Optional reference note. May be omitted.","string",[
        ("Save the reference note verbatim.",op("copy","note")),
        ("Create the record with no optional fields. Mention the note as background and explicitly omit it.",None)],True)


def combined(domain,k,i,rng):
    x,y=values(rng)
    code=tags(rng)
    exact = op("copy","code")
    net = op("subtract","initial","credit")
    src = dict(initial=x,credit=y)
    dec = lambda v:op("fixed_decimal",v,digits=2)
    if k in (0,1):
        src["code"]=code
        props={"reference":field("string","Exact reference."),"balance":field("number","Outstanding balance.")}
        tree={"reference":exact,"balance":net}
        intent="Record the reference as written and the balance after credit."
        if k==1:
            src["notify"]=rng.choice(["affirm","deny"])
            props["notify"]=field("boolean","Whether to send a notice.")
            tree["notify"]=op("boolean","notify")
            intent+=" Clearly "+src["notify"]+" sending a notice."
            if i%2:
                src["day"]=(date(2026,1,1)+timedelta(days=x)).isoformat()
                props["date"]=field("string","Effective date as YYYYMMDD.")
                tree["date"]=op("date_format","day",source="iso",target="compact")
                intent+=" Include the supplied date in the field format."
        if rng.randrange(2):
            props=dict(reversed(list(props.items())))
        return item(domain,props,tree,src,intent)
    if k==2:
        if i%2==0:
            return item(domain,*scalar("string","Net amount with exactly two decimal places.",dec(net)),
                src,"Record the amount due after applying the credit in the required format.")
        role=rng.choice(("sender","recipient"))
        return item(domain,*scalar("string","Designated name in all capitals.",
            op("uppercase",op("select_role","people",role=role))),roles(rng),
            "Keep both roles clear and enter only the "+role+"'s name in all caps.")
    if k==3:
        src={"unit_price":x,"fee":y,"units":rng.randint(2,9)}
        return item(domain,*scalar("string","Total due as a two-decimal string.",
                    dec(op("multiply",op("add","unit_price","fee"),"units"))),src,
                    "The fee is added PER UNIT to the unit price. Log total due for all units to two decimal places.")
    codes = [code,tags(rng)]
    props={"rows":{"type":"array","description":"Two entries in request order.",
        "items":{"type":"object","required":["ref","amount"],"properties":{
            "ref":field("string","Exact reference."),"amount":field("number","Amount after credit.")}}}}
    tree = {"rows":[]}
    src={}
    for j in range(2):
        a,b=values(rng)
        src.update({f"ref{j}":codes[j],f"initial{j}":a,f"credit{j}":b})
        tree["rows"].append({"ref":op("copy",f"ref{j}"),"amount":op("subtract",f"initial{j}",f"credit{j}")})
    return item(domain,props,tree,src,"Log both records in order, preserving each code and entering each remaining amount after its own credit.")
