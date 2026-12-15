"""Prepare blinded review packets, preserve disagreements, never assign consensus by vote."""
from collections import Counter, defaultdict
import argparse
import re
from pathlib import Path
import sys
from datetime import date

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.io import rows,load,save,fingerprint,digest
from opex_v2.blueprints import compile_example,review_packet
from opex_v2.schema import equal,score
from opex_v2.encoding import Codec,serialize

PILOT=ROOT/"data/TOOLOPEX_V2/v1/pilot01"
REVIEW_KEYS = {"id","arguments","field_evidence","operation_hypotheses","ambiguities"}
WRITERS = ("A","B","C","C","A","B","C","A","B","C")


def pack(n):
    name=f"pack{n:02d}.jsonl"
    plan=load(PILOT/"PILOT_PLAN.json")
    path=PILOT/"private"/name
    hashes={k.replace(chr(92),"/"):v for k,v in plan["files"].items()}
    assert digest(path)==hashes["private/"+name]
    assert digest(PILOT/"writing"/name)==hashes["writing/"+name]
    drafts=list(rows(PILOT/"drafts"/name))
    assert len(drafts)==40
    for b,r in zip(rows(path),drafts,strict=True):
        assert b["id"]==r["id"] and set(r)=={"id","query","issue"},r
        assert isinstance(r["query"],str) and r["query"].strip() or r["issue"]
        yield b,r


def prepare(numbers):
    for n in numbers:
        draft=list(pack(n))
        view=[review_packet(b,r["query"]) for b,r in draft]
        assert all(set(r)=={"id","tool","query"} for r in view)
        view.sort(key=lambda x:fingerprint(["blind-v1",x["id"]]))
        out=PILOT/"blind"/f"review{n:02d}.jsonl"
        save(out,view,lines=True)
        print(out.name,len(view),digest(out))


def screening(b,query,audit):
    flags=[]
    for k,x in b["sources"].items():
        if k=="people":
            for person in x:
                if person["value"] not in query:flags.append("missing_party")
        elif k in ("decision","intent","notify","preference"):
            continue
        elif k=="day":
            d=date.fromisoformat(x)
            if not (str(d.year) in query and
                    (d.strftime("%b").lower() in query.lower() or x in query)):
                flags.append("check_date")
        elif isinstance(x,str):
            if x not in query:flags.append("missing_literal:"+k)
        else:
            if not re.search(r"(?<![0-9])"+re.escape(str(x))+r"(?![0-9])",query):
                flags.append("check_number:"+k)
    if re.search(r"\bE[1-4]\b|blueprint|expert.id|<\|",query,re.I):
        flags.append("metadata")
    for path,leaf in audit["leaves"].items():
        step=leaf["steps"][-1]
        if step["op"] in ("copy","select_role","boolean","enum_map","lower_bound"):
            continue
        result=str(step["result"])
        if result and re.search(r"(?<![\w.])"+re.escape(result)+r"(?![\w.])",query):
            flags.append("possible_leak:"+path)
    return flags


def analyze(numbers,out):
    codec=Codec(ROOT/".local/opex_v2/tokenizer")
    stats,flags,checks=defaultdict(Counter),[],[]
    unique=defaultdict(list)
    for n in numbers:
        name=f"review{n:02d}.jsonl"
        blind=list(rows(PILOT/"blind"/name))
        reviewed=list(rows(PILOT/"reviews"/name))
        assert len(blind)==len(reviewed)==40 and all(set(x)==REVIEW_KEYS for x in reviewed)
        index={x["id"]:x for x in reviewed}
        assert len(index)==40
        frozen={x["id"]:x for x in blind}
        for b,r in pack(n):
            query=r["query"]
            uid=b["id"]
            assert frozen[uid]==review_packet(b,query)
            rev=index[uid]
            example,ops,audit=compile_example(b,query)
            prompt=codec.prompt(example["tool"],query)
            gold=example["arguments"]
            ids=codec.answer(gold)
            trace=codec.trajectory(prompt,ids)
            assert len(ids)<=512 and len(prompt.ids)+len(ids)<=4096
            assert score(serialize(gold),gold,prompt.spec)["correct"]
            assert set(ops["fields"]) <= {t[0] for t in trace}
            reasons=screening(b,query,audit)
            if rev["ambiguities"]:reasons.append("ambiguity")
            if r["issue"]:reasons.append("writer_issue")
            if not equal(rev["arguments"],gold):
                reasons.append("disagreement")
            if not rev["field_evidence"] and gold:reasons.append("no_evidence")
            if not rev["operation_hypotheses"] and gold:reasons.append("no_explanation")
            key=" ".join(query.lower().split())
            unique[key].append(uid)
            rec=dict(id=uid,batch=n,writer=WRITERS[n-1],query=query,gold=gold,review=rev,
                     flags=reasons,group=b["lineage"]["source_group"],labels=ops["fields"])
            checks.append(rec)
            stats[n].update(["total"])
            stats[n].update(set(x.split(":")[0] for x in reasons))
            if reasons:flags.append(rec)
    save(out/"CHECKS.jsonl",checks,lines=True)
    save(out/"FLAGS.jsonl",flags,lines=True)
    dup=[v for v in unique.values() if len(v)>1]
    save(out/"SUMMARY.json",dict(by_batch=stats,duplicates=dup,flags=len(flags),rows=len(checks)))
    print(stats,"duplicates",dup,"flagged",len(flags))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["blind","analyze"])
    p.add_argument("packs",type=int,nargs="+")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.mode=="blind":prepare(a.packs)
    else:analyze(a.packs,a.out)
