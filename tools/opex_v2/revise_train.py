"""New revision. Preserve originals and group IDs. Blind-check all affected families."""
from bulk_review import *
from opex_v2.release_language import CONTEXT
from opex_v2.language import CHOICE
from opex_v2.blueprints import execute
from opex_v2.pilot import NAMES

REV=BASE/"train_candidate_02"
OUT2=ROOT/"output/V2_P4_TRAIN_02"
PAIR_TEXT={
"a.5":'My date reads "{when}". I can use {fmt} here. Put [[the reformatted date|the original wording]] in {date}.',
"a.6":'Our form offers {fmt} for "{when}". Fill in {date} using [[the offered format|the original form]].',
"b.5":'Source "{when}". Conversion option {fmt}. Set {date} to the [[converted|original]] date.',
"b.6":'For {date}, choose the [[converted|unaltered]] text. Input "{when}", conversion to {fmt} available.',
"c.5":'Could you enter "{when}" in {date} [[using|skipping]] the optional conversion to {fmt}?',
"c.6":'The date on this {record} is "{when}". The alternative format is {fmt}. Please use the [[alternative format|original spelling]] for {date}.',
"a.3":'My reference is "{tag}". There is a {casing} option. Put the [[converted|unchanged]] reference in {code}.',
"b.3":'File "{tag}" in {code}. [[Apply|Avoid]] the {casing} conversion.',
"c.3":'Could you enter "{tag}" in {code} with the {casing} option turned [[on|off]]?'}


def improve(b):
    q=b["query"]
    l=b["lineage"]
    ctx=l["context_id"]
    prefix=CONTEXT[ctx].format(**b["background"]) if ctx is not None else ""
    if prefix.endswith(", ") and q.startswith(prefix[:-2]+". "):prefix=prefix[:-2]+". "
    assert q.startswith(prefix)
    main=q[len(prefix):]
    origin=b["origins"][0]
    loc=origin["template"]
    reason=None
    # Never lowercase a proper name after a background introduction.
    if loc in ("a.12","a.64"):
        person=b["sources"]["s0_b"]
        if main.startswith(person.lower()+" "):
            assert prefix.endswith(", ")
            main=person+main[len(person):]
            reason="proper name"
        assert main.startswith(person+" ")
    if l["source"]=="D3_pairs" and loc in PAIR_TEXT:
        _,keys=make_tool(l["family"],l["tool_version"])
        v={k[3:]:val for k,val in b["sources"].items() if k.startswith("s0_")}
        from opex_v2.scenarios import context
        phrase=CHOICE.sub(lambda m:m.group(1+origin["choice"]),PAIR_TEXT[loc])
        main=phrase.format(**{**context(l["family"]),**keys,**v})
        if prefix.endswith(", "):main=main[0].lower()+main[1:]
        reason="expose both options"
        origin["template"]="v4."+loc
        l["template_id"]="TRAIN.v4."+loc
        l["parent_ids"].append("TRAIN.language.v4."+loc)
    assert (q!=prefix+main)==bool(reason)
    if reason:
        l["supersedes"]=b["id"]
        l["change"]=reason
        l["generator"]="train.v4"
        b["query"]=prefix+main
        b["id"]=l["id"]=fingerprint(["train.v4",l["source_group"],b["query"]])[:24]
    return b


def prepare():
    data=[]
    review=[]
    stats=Counter()
    for b in rows(CANDIDATE/"private.jsonl"):
        old=execute(b)[0]
        loc=b["origins"][0]["template"]
        b=improve(b)
        l=b["lineage"]
        assert execute(b)[0]==old
        data.append(b)
        if "change" in l:stats[l["change"]]+=1
        if loc in ("a.12","a.64") or "change" in l:
            review.append(review_packet(b,b["query"]))
    assert len({norm(x["query"]) for x in data})==len(data)==16000
    assert stats["proper name"]==37
    pair=defaultdict(set)
    for b in data:
        if b["lineage"]["pair_id"]:pair[b["lineage"]["pair_id"]].add(re.sub(r"[\w\s]","",b["query"]))
    assert len(pair)==2000 and all(len(s)==1 for s in pair.values())
    REV.mkdir(exist_ok=False)
    write_ordered(REV/"private.jsonl",data)
    review.sort(key=lambda x:fingerprint(["blind-v4",x["id"]]))
    for i in range(0,len(review),50):
        write_ordered(REV/"blind"/f"r{i//50:02}.jsonl",review[i:i+50])
    save(REV/"PLAN.json",dict(changes=stats,review=len(review),files={p.relative_to(ROOT).as_posix():digest(p)
        for p in [Path(__file__),CANDIDATE/"PLAN.json",REV/"private.jsonl",*(REV/"blind").glob("*.jsonl")]}))
    print(stats,len(review))


if __name__=="__main__":
    from inventory import norm
    prepare()
