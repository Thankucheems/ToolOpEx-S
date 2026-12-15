"""Join only solved and audited TRAIN rows; keep blind annotations and old versions separate."""
from revise_train import *
from opex_v2.io import digest
from opex_v2.encoding import serialize

DEST=BASE/"synthetic"/"TRAIN"


def checked_review(packet,answers,ids=None):
    requests=list(rows(packet))
    solved=list(rows(answers))
    assert len(requests)==len(solved)
    review={r["id"]:r for r in solved}
    assert len(review)==len(requests)
    if ids is not None:assert ids==[x["id"] for x in requests[:max(5,ceil(len(requests)*.1))]]
    for x in requests:
        r=review[x["id"]]
        assert set(x)==ALLOWED and set(r)==REVIEW
        assert r["field_evidence"] and r["operation_hypotheses"]
        yield x,r


def combined():
    index=load(OUT/"BLIND_INDEX.json")
    logs={t:load(CANDIDATE/"reviews"/t/"REVIEW_LOG.json") for t in "abc"}
    solutions={}
    samples=set()
    for name,d in index.items():
        t=d["team"]
        batch=CANDIDATE/"blind"/t/name
        assert digest(batch)==d["sha256"]
        ids=logs[t]["sample_ids"][name]
        assert len(ids)==d["inspect"]
        samples.update(ids)
        for x,r in checked_review(batch,CANDIDATE/"reviews"/t/name,ids):
            solutions[x["id"]]=(x,r,t)
    assert len(solutions)==16000
    if (REV/"reviews/REVIEW_LOG.json").exists():
        logged=canonical(load(REV/"reviews/REVIEW_LOG.json"))
        for file in sorted((REV/"blind").glob("*.jsonl")):
            for i,(x,r) in enumerate(checked_review(file,REV/"reviews"/file.name)):
                if i<5:
                    assert x["id"] in logged
                    samples.add(x["id"])
                solutions[x["id"]]=(x,r,"revision")
    return solutions,samples


def audit_batches():
    summaries={}
    samples=[]
    by_batch=defaultdict(list)
    all_ids=set()
    for b in rows(REV/"private.jsonl"):
        by_batch[b["lineage"]["batch"]].append(b)
        all_ids.add(b["id"])
    flagged={x["id"] for x in rows(OUT/"FLAGS.jsonl")}
    assert not flagged.intersection(all_ids)
    old,new=combined()
    for batch,group in sorted(by_batch.items()):
        kinds=Counter()
        domains=set()
        groups=set()
        n=miss=0
        for b in group:
            l=b["lineage"]
            groups.add(l["source_group"])
            kinds[l["source"]]+=1
            domains.add(l["family"])
            n+=int(l.get("supersedes",b["id"]) in new)
            if "supersedes" in l:miss+=1
            else:
                x,r,t=old[b["id"]]
                assert x==review_packet(b,b["query"])
                assert equal(execute(b)[0],r["arguments"]) and not r["ambiguities"]
        assert len(groups)==40 and n>=max(5,ceil(len(group)*.1))
        summaries[batch]=dict(families=len(domains),sampled=n,size=len(group),source=kinds,changed=miss)
        chosen=min(group,key=lambda b:fingerprint(["review by batch",b["id"]]))
        samples.append(dict(id=chosen["id"],batch=batch,q=chosen["query"],answer=execute(chosen)[0],
                            templates=[o["template"] for o in chosen["origins"]]))
    save(OUT2/"BATCH_QA.json",summaries)
    save(OUT2/"MAIN_SAMPLE.jsonl",samples,lines=True)
    print(len(summaries),Counter(s["sampled"] for s in summaries.values()),
          Counter(s["families"] for s in summaries.values()))


def publish():
    status=load(OUT2/"PROGRAM_CHECKS.json")
    assert status["passed"] and status["data"]==digest(REV/"private.jsonl")
    assert len(load(OUT2/"BATCH_QA.json"))==350
    assert (REV/"reviews/REVIEW_LOG.json").exists()
    solved,samples=combined()
    stats=Counter()
    products=defaultdict(list)
    revisions=0
    flags=[]
    numeric_forms=[]
    for b in rows(REV/"private.jsonl"):
        uid=b["id"]
        l=b["lineage"]
        visible,r,who=solved[uid]
        assert visible==review_packet(b,b["query"])
        assert serialize(visible["tool"])==serialize(b["tool"])
        example,labels,audit=compile_example(b,b["query"])
        if not equal(r["arguments"],example["arguments"]) or r["ambiguities"]:
            flags.append(dict(id=uid,q=b["query"],observed=r["arguments"],expected=example["arguments"],
                ambiguities=r["ambiguities"]))
        elif not equal(r["arguments"],example["arguments"],strict=True):
            # The registered scorer accepts mathematical equality only for JSON numbers.
            assert len(example["arguments"])==1 and b["origins"][0]["kind"]=="percent"
            key,value=next(iter(example["arguments"].items()))
            assert b["tool"]["parameters"][key]["type"]=="number"
            assert type(value)==int and type(r["arguments"][key])==float and r["arguments"][key]==value
            numeric_forms.append(dict(id=uid,observed=r["arguments"],expected=example["arguments"]))
        if who=="revision":revisions+=1
        stats[who]+=1
        products["examples"].append(example)
        products["operations"].append(labels)
        products["blueprints"].append(audit)
        products["reviews"].append(dict(**r,reviewer=who,context_sample=uid in samples))
        products["lineage"].append(dict(**l,review=who))
    if flags:
        print("unresolved",len(flags),flags[:3])
        raise ValueError("Do not release")
    assert revisions==1244
    save(OUT2/"NUMERIC_FORMS.jsonl",numeric_forms,lines=True)
    DEST.mkdir(parents=True,exist_ok=False)
    docs={}
    for name,items in products.items():
        assert len(items)==16000
        path=DEST/(name+".jsonl")
        write_ordered(path,items)
        docs[name]=digest(path)
    save(DEST/"MANIFEST.json",dict(files=docs,reviewers=stats,rows=status["rows"],groups=status["groups"],
        primary_context_samples=sum(r["context_sample"] for r in products["reviews"]),
        provenance={f.relative_to(ROOT).as_posix():digest(f) for f in (Path(__file__),CANDIDATE/"PLAN.json",
            REV/"PLAN.json",OUT/"FLAGS.jsonl",OUT2/"BATCH_QA.json",OUT2/"PROGRAM_CHECKS.json")}))
    print(stats,docs["examples"])


if __name__=="__main__":
    if sys.argv[1:]==["batches"]:audit_batches()
    elif sys.argv[1:]==["release"]:publish()
    else:raise ValueError("batches or release")
