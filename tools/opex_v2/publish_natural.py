"""D1 release keeps immutable inputs, no repaired labels and the entire original CALIB."""
from natural_review import *
from natural_filter import risks,possible_chains

DEST=BASE/"natural"


def release():
    for path,h in load(OUT/"PLAN.json")["files"].items():
        assert digest(ROOT/path)==h
    for team,h in load(OUT/"BLIND_STATS.json")["reviews"].items():
        assert digest(CANDIDATE/"reviews"/(team+".jsonl"))==h
    selected=list(rows(OUT/"BLIND_CHECKS.jsonl"))
    trust=Counter()
    disposition=Counter()
    affected=Counter()
    records=defaultdict(list)
    groupids=defaultdict(set)
    families=defaultdict(set)
    ids=set()
    supervised=set()
    exposures=[]
    kept=set()
    status={}
    for r in rows(CANDIDATE/"private.jsonl"):
        uid=r["id"]
        assert uid not in ids
        ids.add(uid)
        part=r["partition"]
        example=r.pop("example")
        fields=r.pop("fields")
        if r["status"]=="train":
            flags=sorted(set(risks(example)))
            if flags:
                affected.update(flags)
                r.update(status="quarantine",reasons=flags)
        if r["status"]=="train":
            for p,z in fields.items():
                if z["reason"]=="decade boundary in declared range":
                    z.update(labels=[],active=False,confidence="B",reason="decade mapping ambiguous process")
                assert z["active"]==bool(z["labels"])==(z["confidence"]=="A")
                trust[z["confidence"]]+=1
                if z["active"]:
                    trust["+".join(z["labels"])]+=1
                    supervised.add(uid)
            records["TRAIN/operations"].append(dict(id=uid,fields=fields))
            kept.add(uid)
            for possible in possible_chains(dict(example=example)):
                exposures.append(dict(id=uid,candidate=possible))
        status[uid]=r["status"]
        disposition[r["status"]]+=1
        if r["status"]=="quarantine":
            records["quarantine"].append(r)
        else:
            records[part+"/examples"].append(example)
            records[part+"/lineage"].append(r)
            groupids[part].add(r["source_group"])
            families[part].add(r["family"])
    assert len(ids)==19285 and disposition["calibration"]==964 and disposition["train"]==len(kept)
    assert not groupids["TRAIN"]&groupids["CALIB"]
    assert not families["TRAIN"]&families["CALIB"]
    assert {x["id"] for x in records["TRAIN/operations"]}==kept
    discrepant=[r for r in selected if r["expected"] and (not r["value_ok"] or r["expected"]!=r["guessed"])]
    assert all(r["id"] not in kept or r["rule"]=="decade boundary in declared range" for r in discrepant)
    reviews=[dict(**r,final_status=status[r["id"]]) for r in selected]
    records["reviews"]=reviews
    save(OUT/"POTENTIAL_CHAINS.jsonl",exposures,lines=True)
    report=dict(counts=disposition,secondary_flags=affected,confidence=trust,supervised_rows=len(supervised),
        examples_with_no_supervision=len(kept-supervised),groups={p:len(v) for p,v in groupids.items()},
        families={p:len(v) for p,v in families.items()},possible_chains=Counter(v["candidate"] for v in exposures),
        holdout_claim="Controlled synthesis only. D1 may contain equivalent implicit compositions.",
        sampled_active_initial=sum(r["expected"] is not None for r in selected),initial_discrepancies=len(discrepant),
        retained_reviewed_active=sum(r["expected"] is not None and r["id"] in kept and
                 r["rule"]!="decade boundary in declared range" for r in selected))
    DEST.mkdir(exist_ok=False)
    files={}
    for key,items in records.items():
        file=DEST/(key+".jsonl")
        write_ordered(file,items)
        files[key]=digest(file)
    save(DEST/"MANIFEST.json",dict(files=files,summary=report,inputs={p.relative_to(ROOT).as_posix():digest(p) for p in (
        Path(__file__),ROOT/"tools/opex_v2/natural_filter.py",OUT/"PLAN.json",OUT/"BLIND_STATS.json",
        OUT/"POTENTIAL_CHAINS.jsonl",OUT/"BLIND_CHECKS.jsonl")}))
    print(report)


if __name__=="__main__":release()
