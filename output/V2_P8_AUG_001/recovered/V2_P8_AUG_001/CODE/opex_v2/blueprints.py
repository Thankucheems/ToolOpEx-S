"""Offline only. Compiles typed source expressions to strictly separated records."""
from datetime import date,datetime
from decimal import Decimal,ROUND_HALF_EVEN,localcontext,Inexact
from fractions import Fraction
import math
import re

from .schema import schema,pointer,valid
from .io import fingerprint

GROUPS = {
    "E1":("copy","select_role"),"E2":("enum_map","boolean"),
    "E3":("add","subtract","multiply","divide","unit_scale","lower_bound"),
    "E4":("fixed_decimal","percent_decimal","date_format","lowercase","uppercase","join")}
LABEL = {op:k for k,ops in GROUPS.items() for op in ops}
UNITS = {("km","m"):1000,("m","cm"):100,("kg","g"):1000,("h","min"):60,
         ("min","s"):60,("m","km"):"0.001",("cm","m"):"0.01",("g","kg"):"0.001"}
FORMATS = {"iso":"%Y-%m-%d","compact":"%Y%m%d","dmy":"%d/%m/%Y",
           "mdy":"%m/%d/%Y","long":"%B %d, %Y"}


def number(x):
    if type(x) not in (int,float,Decimal) or not math.isfinite(x):
        raise ValueError("finite number required")
    return Decimal(str(x))


def native(x):
    if not isinstance(x,Decimal):
        return x
    result = int(x) if x==int(x) else float(x)
    if number(result)!=x:
        raise ValueError("lossy serialization")
    return result


def calculate(op,args,options):
    if op not in LABEL:
        raise ValueError("unknown operation")
    n = len(args)
    if op=="join":
        sep = options["sep"]
        if n<2 or not isinstance(sep,str) or not all(isinstance(x,str) for x in args):
            raise ValueError("bad join")
        return sep.join(args)
    binary = op in ("add","subtract","multiply","divide","lower_bound")
    if n != (2 if binary else 1):
        raise ValueError("operator arity")
    v = args[0]
    if op=="copy":
        if type(v) not in (str,int,float,bool,Decimal):
            raise ValueError("copy scalar only")
        return v
    if op=="select_role":
        role = options["role"]
        found = [x["value"] for x in v if x["role"]==role]
        if len(found)!=1:
            raise ValueError("missing or ambiguous role")
        return calculate("copy",found,{})
    if op=="boolean":
        if v not in ("affirm","deny"):
            raise ValueError("unknown polarity")
        return v=="affirm"
    if op=="enum_map":
        if v not in options["map"] or options["map"][v] not in options["enum"]:
            raise ValueError("unresolved mapping")
        return options["map"][v]
    if op in ("lowercase","uppercase"):
        if not isinstance(v,str) or not v.isascii():
            raise ValueError("case transform requires ASCII")
        return v.lower() if op=="lowercase" else v.upper()
    if op=="date_format":
        fmt = FORMATS[options["source"]]
        dt = datetime.strptime(v,fmt).date()
        if dt.strftime(fmt)!=v or dt.year<1000:
            raise ValueError("ambiguous or noncanonical date")
        return dt.strftime(FORMATS[options["target"]])
    x = number(v)
    if op=="fixed_decimal":
        k = options["digits"]
        if type(k)!=int or not 0<=k<=6:
            raise ValueError("unsupported precision")
        rounded = x.quantize(Decimal(1).scaleb(-k),rounding=ROUND_HALF_EVEN)
        return format(abs(rounded) if not rounded else rounded,f".{k}f")
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.traps[Inexact] = True
        if op=="unit_scale":
            return x*Decimal(UNITS[(options["source"],options["target"])])
        if op=="percent_decimal":
            return x/100
        y = number(args[1])
        if op=="add": return x+y
        if op=="subtract": return x-y
        if op=="multiply": return x*y
        if op=="lower_bound": return max(x,y)
        if op=="divide":
            if not y:
                raise ValueError("division by zero")
            return x/y
    raise ValueError(op)


def verify(op,x,y,kw):
    """Independent numeric identities and representation checks at each node."""
    q = lambda z: Fraction(str(z))
    if op in ("add","subtract","multiply","divide","lower_bound"):
        a,b = map(q,x)
        ok = {"add":q(y)-a==b,"subtract":q(y)+b==a,"multiply":q(y)==a*b,
              "divide":b!=0 and q(y)*b==a,"lower_bound":q(y) in (a,b) and q(y)>=a and q(y)>=b}[op]
    elif op=="percent_decimal":
        ok = q(y)*100==q(x[0])
    elif op=="unit_scale":
        ratios = {"km":1000,"m":1,"cm":Fraction(1,100),"kg":1000,"g":1,"h":3600,"min":60,"s":1}
        ok = q(y)*ratios[kw["target"]]==q(x[0])*ratios[kw["source"]]
    elif op=="fixed_decimal":
        k = kw["digits"]
        ok = (q(y)*10**k==round(q(x[0])*10**k)
              and bool(re.fullmatch(r"-?(?:0|[1-9][0-9]*)"+(rf"\.[0-9]{{{k}}}" if k else ""),y)))
    elif op=="date_format":
        ok = (datetime.strptime(y,FORMATS[kw["target"]]).strftime(FORMATS[kw["source"]])==x[0])
    elif op=="join":
        ok = y==x[0]+"".join(kw["sep"]+z for z in x[1:])
    elif op in ("uppercase","lowercase"):
        ok = x[0].casefold()==y.casefold() and not any(
            (c.islower() if op=="uppercase" else c.isupper()) for c in y)
    elif op=="select_role":
        ok = [z["value"] for z in x[0] if z["role"]==kw["role"]]==[y]
    elif op=="boolean":
        ok = y is (x[0]=="affirm")
    elif op=="enum_map":
        ok = x[0] in [k for k,v in kw["map"].items() if v==y]
    else:
        ok = op=="copy" and y==x[0] and type(y)==type(x[0])
    if not ok:
        raise ValueError("identity failed: "+op)


def execute(blueprint):
    sources = blueprint["sources"]
    leaves = {}
    def build(node,path):
        if isinstance(node,list):
            return [build(child,pointer(path,i)) for i,child in enumerate(node)]
        if "$op" not in node:
            return {k:build(child,pointer(path,k)) for k,child in node.items()}
        steps,refs = [],[]
        def evaluate(expr):
            if isinstance(expr,str):
                refs.append(expr)
                return sources[expr]
            if set(expr)=={"constant"} and expr["constant"]==100:
                return 100
            op = expr["$op"]
            args = [evaluate(t) for t in expr["args"]]
            options = expr.get("options",{})
            y = calculate(op,args,options)
            verify(op,args,y,options)
            steps.append(dict(op=op,args=[native(v) for v in args],options=options,result=native(y)))
            return y
        result = native(evaluate(node))
        labels = sorted({LABEL[s["op"]] for s in steps})
        leaves[path] = dict(labels=labels,sources=refs,steps=steps)
        return result
    arguments = build(blueprint["tree"],"")
    spec,warnings = schema(blueprint["tool"])
    if warnings or not valid(arguments,spec):
        raise ValueError(("invalid synthetic schema or result",warnings))
    return arguments,leaves


def writing_packet(b):
    return {k:b[k] for k in ("id","tool","scenario","sources","intent","style")}


def review_packet(b,query):
    return {"id":b["id"],"tool":b["tool"],"query":query}


def compile_example(b,query):
    args,leaves = execute(b)
    answer = {**review_packet(b,query),"arguments":args}
    operations = {"id":b["id"],"fields":{p:dict(labels=v["labels"],sources=v["sources"],
                  confidence="A",active=True) for p,v in leaves.items()}}
    audit = {**b,"leaves":leaves,"arguments":args,"example_sha256":fingerprint(answer)}
    return answer,operations,audit
