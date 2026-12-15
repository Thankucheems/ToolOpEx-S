"""One immutable entry per completed candidate, even when its peer failed."""
from pathlib import Path
import argparse
import hashlib
import json
from calibration import calibration
from plan_fit import OUT,ROOT,DATA,P7
from opex_v2.io import load,save,digest,fingerprint,rows
from opex_v2.material import rate,calendar,dataset
from opex_v2.schedule import width


def folder(name):
    assert name.startswith("V2_P8_") and Path(name).name==name
    d=ROOT/"output"/name
    p=d/"recovered"/name
    assert load(d/"COMPLETION.json")["completion"]==load(p/"EXIT.json")
    assert load(d/"RECOVERY.json")["sha256"]==digest(d/"RESULTS.tar.gz")
    return p


def history(p,label,contract):
    begin=load(p/"BEGIN.json")
    current=list(rows(p/"updates.jsonl"))
    prior=begin["prior"]
    overlap=[]
    chain=[]
    if prior:
        src=Path(prior["source"])
        assert src.parent.name==label
        old=folder(src.parents[1].name)/label
        assert digest(old/src.name)==prior["digest"] and load(old/src.name)==prior["receipt"]
        assert prior["receipt"]["step"]==begin["start_step"]
        assert load(old/"CONTRACT.json")==contract
        old_log,chain,overlap=history(old,label,contract)
        n=begin["start_step"]
        for a,b in zip(old_log[n:],current):
            assert {k:v for k,v in a.items() if k!="seconds"}=={k:v for k,v in b.items() if k!="seconds"},a["step"]
            overlap.append(a["step"])
        current=old_log[:n]+current
    assert all(r["step"]==i+1 for i,r in enumerate(current))
    chain.append(dict(run=p.parent.name,start=begin["start_step"],end=len(current)))
    return current,chain,overlap


def check(run,label):
    base=folder(run)
    p=base/label
    plan=load(base/"PLAN.json")
    spec=plan["registration"]
    assert spec["freeze"]==P7
    assert load(p/"EXIT.json")["exit_code"]==0
    loaded=load(p/"LOADED.json")
    h=load(p/"HANDLE.json")
    assert loaded["uuid"].removeprefix("GPU-")==h["gpu_uuid"].removeprefix("GPU-")
    contract=load(p/"CONTRACT.json")
    seed,recipe,arm=contract["seed"],contract["recipe"],contract["arm"]
    assert contract["implementation"]==spec["core"]
    assert contract["opened"]==loaded["opened"]
    assert all(plan["source_sha256"]["opex_v2/"+f]==v for f,v in spec["core"].items())
    done=load(p/"DONE.json")
    trained=load(p/"TRAINED.json")
    assert done["trained"]==digest(p/"TRAINED.json")
    assert done["weights"]==trained["weights"]
    for k,v in trained["weights"].items():
        if (p/"weights"/k).exists():assert digest(p/"weights"/k)==v
    assert trained["checkpoint"]["log_sha"]==digest(p/"updates.jsonl")
    log,chain,overlap=history(p,label,contract)
    assert len(log)==trained["step"]==contract["steps"]
    assert fingerprint([r["ids"] for r in log])==contract["order"]
    assert fingerprint([r["width"] for r in log])==contract["micro"]
    pool=DATA/"training_v1"
    assert digest(pool/"MANIFEST.json")==spec["manifest"]
    samples,_,_=dataset(pool,"B0",recipe)
    order=calendar(samples,seed)
    for i,(entry,g) in enumerate(zip(log,order,strict=True)):
        batch=[samples[j] for j in g]
        assert [r.uid for r in batch]==entry["ids"] and width(batch)==entry["width"]
        # Windows and Linux libm differ by ~1 ulp for some cosines. The
        # actual Linux schedule is retained and hashed for exact arm pairing.
        assert abs(entry["lr"]-rate(i+1,len(order),contract["peak"]))<=contract["peak"]*5e-16
        assert entry["answer_tokens"]==sum(len(r.answer) for r in batch)
        assert entry["prompt_tokens"]==sum(len(r.prompt) for r in batch)
    cal=calibration(p,spec)
    summary=dict(registration=fingerprint(spec),arm=arm,seed=seed,lr=contract["peak"],recipe=recipe,
        chain=chain,identical_replay=overlap,weights=done["weights"],final=trained["final"],
        qv=loaded["initial_qv"],init=loaded["initial_all"],parameters=loaded["parameters_by_part"],
        peak=trained["peak"],last_seconds=done["seconds"],calib=cal,receipt=done["reports"],
        actual_lr=fingerprint([r["lr"] for r in log]),updates=len(log),totals={k:sum(r[k] for r in log) for k in
            ("prompt_tokens","answer_tokens","padded_tokens","seconds")},
        ce=[sum(r["ce"] for r in log[i:i+100])/100 for i in (0,len(log)-100)])
    f=OUT/"registered"/recipe/(label+".json")
    if f.exists():assert load(f)==summary
    else:save(f,summary)
    print(label,cal["score"],cal["counts"]["Native"],len(overlap),summary["ce"])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("run")
    args=a.parse_args()
    d=folder(args.run)
    for j in load(d/"EXIT.json")["jobs"]:
        if j["exit_code"]==0:check(args.run,j["name"])
