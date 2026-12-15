"""Blind leaf-level native check. Keep candidate problems and policy decisions separate."""
from natural_corpus import *
from opex_v2.schema import equal
from opex_v2.io import canonical
from opex_v2.natural import leaves

MAP={"E1":"COPY","E2":"SEMANTIC","E3":"COMPUTE","E4":"FORMAT","E3+E4":"COMPUTE+FORMAT"}


def review():
    plan=load(OUT/"PLAN.json")
    for path,h in plan["files"].items():assert digest(ROOT/path)==h
    selected=load(OUT/"SAMPLING.json")["selected"]
    gold={fingerprint(["D1.1.anonymous",x["id"]])[:20]:x for x in rows(CANDIDATE/"private.jsonl")
            if x["id"] in selected}
    assert len(gold)==len(selected)
    summary=defaultdict(Counter)
    details=[]
    covered=set()
    for who in "abc":
        answers=list(rows(CANDIDATE/"reviews"/(who+".jsonl")))
        requests={x["id"]:x for x in rows(CANDIDATE/"blind"/(who+".jsonl"))}
        assert len(answers)==len(requests) and {r["id"] for r in answers}==set(requests)
        for r in answers:
            assert set(r)=={"id","arguments","field_evidence","operation_hypotheses","ambiguities"}
            b=gold[r["id"]]
            x=b["example"]
            assert requests[r["id"]]==dict(id=r["id"],tool=x["tool"],query=x["query"])
            covered.add(b["id"])
            ref=dict(leaves(x["arguments"]))
            response=dict(leaves(r["arguments"]))
            same=equal(x["arguments"],r["arguments"])
            for sel in selected[b["id"]]:
                path,rule=sel["path"],sel["rule"]
                stats=summary[rule]
                stats["n"]+=1
                f=b["fields"].get(path,{})
                op=MAP.get("+".join(f.get("labels",[])))
                hypoth=r["operation_hypotheses"].get(path)
                match=path in response and equal(ref[path],response[path]) if path else same
                stats["object_agree"]+=int(same)
                stats["leaf_agree"]+=int(match)
                stats["ambiguity"]+=int(bool(r["ambiguities"]))
                if op:
                    stats["op_agree"]+=int(op==hypoth)
                    stats["both"]+=int(op==hypoth and match)
                details.append(dict(id=b["id"],who=who,rule=rule,path=path,expected=op,guessed=hypoth,
                    value_ok=match,object_ok=same,ambiguous=r["ambiguities"],query=x["query"],
                    reference=x["arguments"],inferred=r["arguments"],reasons=b["reasons"],
                    field=f,review_id=r["id"]))
    assert covered==set(selected)
    save(OUT/"BLIND_CHECKS.jsonl",details,lines=True)
    save(OUT/"BLIND_STATS.json",dict(summary=summary,requests=len(covered),
        reviews={t:digest(CANDIDATE/"reviews"/(t+".jsonl")) for t in "abc"}))
    for k,v in summary.items():print(k,dict(v))


if __name__=="__main__":review()
