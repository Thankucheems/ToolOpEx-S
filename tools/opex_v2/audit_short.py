"""Reconcile P7 real GPU receipts with the common schedule and data access contract."""
from pathlib import Path
from collections import Counter
from remote import ROOT
from opex_v2.io import digest,save,load

OUT=ROOT/"output/V2_P7_INTERFACE_01"


def collect(runs):
    report={}
    for name in runs:
        folder=ROOT/"output"/name
        completion=load(folder/"COMPLETION.json")["completion"]
        assert completion["exit_code"]==0
        result=folder/"recovered"/name
        plan=load(folder/"PLAN.json")
        for job in plan["jobs"]:
            arm=job["name"]
            path=result/arm
            handle=load(path/"HANDLE.json")
            done=load(path/"DONE.json")
            config=load(path/"LOADED.json")
            assert handle["gpu_uuid"].removeprefix("GPU-")==config["uuid"].removeprefix("GPU-")
            assert load(path/"INIT.json")["maxdiff"]==0.0
            assert load(path/"REPLAY.json")["passed"]
            assert load(path/"RELOAD.json")["same"]
            assert config["deterministic"] and config["checkpoint"] and config["visible"]==1
            inputs=set(config["opened"])
            if arm=="B0":
                assert all(k.endswith(".tokens.jsonl") for k in inputs)
                assert all(".self_attn." in n and ".lora_" in n for n in config["names"])
            assert any(".trusted." in f for f in inputs)==(arm=="E")
            records=[load(path/f"continuous_{i}.json")["record"] for i in range(3)]
            for i,u in enumerate(records):
                assert u==load(path/f"{'resume' if i==2 else 'repeat'}_{i}.json")["record"]
            demo=load(path/"CALIB_DEMO.json")
            assert len(demo)==4
            report[arm]=dict(run=name,worker=handle["pid"],gpu=handle["gpu_uuid"],peak=done["memory"],
                trainable=config["trainable"],opened=sorted(inputs),qv=config["initial_qv"],init=config["initial_all"],
                ids=[u["ids"] for u in records],ce=[u["ce"] for u in records],lr=[u["lr"] for u in records],
                demo_end=Counter(z["pred"]["finish"] for z in demo),hashes={f.name:digest(f) for f in path.glob("*.json")})
    assert set(report)=={"B0","B1","B2","I","E"}
    for v in report.values():
        for k in ("qv","ids","lr"):assert v[k]==report["B0"][k]
        assert v["ce"][0]==report["B0"]["ce"][0]
    assert report["E"]["init"]==report["I"]["init"]
    return report


if __name__=="__main__":
    data=collect(["V2_P7_SMOKE_01","V2_P7_SMOKE_02"])
    save(OUT/"SHORT_RUNS.json",data)
    for k,v in data.items():print(k,v["trainable"],v["peak"]["reserved"],v["ce"][0])
