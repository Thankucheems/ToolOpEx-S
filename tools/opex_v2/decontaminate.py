"""Freeze group-level exclusions before the first V2 training/selection run."""
from development_inventory import *
from opex_v2.io import fingerprint
from pathlib import Path
import json
from collections import defaultdict

PREFIX=BASE/"natural"
DEST=BASE/"natural_v2"


def main():
    targets={
        "native_dev":list(rows(BASE/"evaluation/NATIVE_DEV/examples.jsonl")),
        "bfcl":list(rows(BASE/"external/bfcl_v4/inputs.jsonl"))}
    indexes={name:{s for r in data for s in input_signatures(r)} for name,data in targets.items()}
    manifest=load(PREFIX/"MANIFEST.json")
    for key,h in manifest["files"].items():assert digest(PREFIX/(key+".jsonl"))==h
    linked=set()
    reasons=defaultdict(list)
    # Include even quarantined D1 rows when testing transitive ancestry.
    assignments={r["id"]:r for r in rows(ROOT/"output/V2_P0_20261213/D1_ASSIGNMENTS.jsonl")}
    for r in rows(ROOT/"data/CYCLE3_DATA/TRAIN.jsonl"):
        uid=r["query_id"]
        l=assignments[uid]
        assert fingerprint(r)==l["source_hash"]
        s=set(signatures(r))
        for name,idx in indexes.items():
            if overlap:=s&idx:
                linked.add(l["group"])
                reasons[l["group"]].append(dict(id=uid,partition=l["partition"],pool=name,
                    signatures=sorted(k for k,v in overlap)))
    files={}
    totals={}
    protected=indexes["native_dev"]|indexes["bfcl"]
    excluded=[]
    retained={}
    for part in ("TRAIN","CALIB"):
        line=list(rows(PREFIX/part/"lineage.jsonl"))
        retained[part]={x["id"] for x in line if x["source_group"] not in linked}
        excluded.extend(x for x in line if x["source_group"] in linked)
        nums=Counter()
        final=[l for l in line if l["id"] in retained[part]]
        stats=dict(raw=len(line),retained=len(final),families=len({x["family"] for x in final}),
            groups=len({x["source_group"] for x in final}),
            dropped_groups=len({x["source_group"] for x in line if x["source_group"] in linked}))
        totals[part]=stats
        for kind in (["examples","lineage","operations"] if part=="TRAIN" else ["examples","lineage"]):
            data=[x for x in rows(PREFIX/part/(kind+".jsonl")) if x["id"] in retained[part]]
            assert [x["id"] for x in data]==[l["id"] for l in final]
            if kind=="examples":
                assert not any(set(signatures(x))&protected for x in data)
            if kind=="operations":
                for x in data:
                    nums["rows_active"]+=int(any(z["active"] for z in x["fields"].values()))
                    for f in x["fields"].values():
                        nums[f["confidence"]]+=1
                        if f["active"]:nums["+".join(f["labels"])]+=1
                stats["trust"]=nums
            file=DEST/part/(kind+".jsonl")
            if file.exists():
                assert not (DEST/"MANIFEST.json").exists()
                assert file.read_bytes()==b"".join((json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode() for x in data)
            else:write_ordered(file,data)
            files[part+"/"+kind]=digest(file)
    if (DEST/"exclusions.jsonl").exists():assert list(rows(DEST/"exclusions.jsonl"))==excluded
    else:save(DEST/"exclusions.jsonl",excluded,lines=True)
    if (DEST/"GROUPS.json").exists():assert load(DEST/"GROUPS.json")==reasons
    else:save(DEST/"GROUPS.json",reasons)
    assert not retained["TRAIN"]&retained["CALIB"]
    save(DEST/"MANIFEST.json",dict(files=files,summary=totals,
        inputs={p.relative_to(ROOT).as_posix():digest(p) for p in [Path(__file__),PREFIX/"MANIFEST.json",
            DEST/"GROUPS.json",DEST/"exclusions.jsonl",OUT/"NATIVE_BFCL_OVERLAP.json"]}))
    print(totals,len(excluded),len(linked))


if __name__=="__main__":main()
