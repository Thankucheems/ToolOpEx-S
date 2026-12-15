"""Bind the real-worker receipts, tests, immutable contracts and current code."""
from pathlib import Path
import sys
import subprocess
from audit_short import OUT,collect
from verify_contract import ROOT,verify
from opex_v2.io import load,digest,save
from opex_v2.schema import schema,score


def path(run,arm):
    d=ROOT/"output"/run
    assert load(d/"COMPLETION.json")["completion"]["exit_code"]==0
    p=d/"recovered"/run/arm
    assert load(p/"EXIT.json")["exit_code"]==0
    return p


def examples():
    gold={"s":"x","n":1}
    spec=schema(dict(parameters={"s":dict(type="string"),"n":dict(type="integer"),
        "present":dict(type="boolean",default=False)},required=["n","s"]))[0]
    for text,capped,expect in [
        ('{"s":"x","n":1}',False,True),('{"n":1.0,"s":"x","present":false}',False,True),
        ('{"n":true,"s":"x"}',False,False),('{"n":"1","s":"x"}',False,False),
        ('{"s":"x","n":1,"n":1}',False,False),('{"s":"x","n":1} more',False,False),
        ('{"n":1}',False,False),('{"s":"x","n":1}',True,False),('{}',False,False),
        ('{"n":1,"s":"x","j":0}',False,False),('',False,False)]:
        metrics=score(text,gold,spec,capped=capped)
        assert metrics["correct"]==expect
        yield dict(text=text,expected=expect,metrics=metrics)


def main():
    checks=verify()
    data=ROOT/"output/V2_P7_DATA_01"
    audits=load(data/"DATA_AUDIT.json")
    dist=load(data/"REMOTE_DATA.json")
    assert audits["manifest"]==dist["files"]["train/MANIFEST.json"]
    for k,v in audits["sources"].items():assert digest(ROOT/k)==v
    for k,v in audits["code"].items():assert digest(ROOT/"repo/opex_v2"/k)==v
    for k,v in dist["files"].items():
        if k.startswith("train/"):assert digest(ROOT/"data/TOOLOPEX_V2/v1/training_v1"/k[6:])==v
    short=collect(["V2_P7_SMOKE_01","V2_P7_SMOKE_02"])
    assert short==load(OUT/"SHORT_RUNS.json")
    mech=path("V2_P7_MECHANISM_01","E")
    causal=load(mech/"CAUSAL.json")
    assert causal["gates_max"]==causal["logits"]["max_abs"]==0 and causal["loss1"][1:3]==causal["loss2"][1:3]
    assert causal["loss1"][3]!=causal["loss2"][3]
    branch=load(mech/"LOCAL.json")
    assert branch["artificial"]["edits"]["mask"]["logits"]["max_abs"]>0
    assert len(load(mech/"ISOLATED.json"))==8
    train=load(mech/"TRAINED.json")
    assert all(v["norm"]>0 for v in train["answer"].values())
    cal=path("V2_P7_CALENDAR_01","E")
    for i in range(3):
        assert load(cal/f"reference_{i}.json")["record"]==load(cal/f"replay_{i}.json")["record"]
    assert len(load(cal/"CENSUS.json"))==10
    decode={}
    for arm in ("B0","E"):
        p=path("V2_P7_BATCH_01",arm)
        mem=load(p/"MEMORIZE.json")
        for flag in (True,False):
            comparisons=load(p/f"COMPARE_{flag}.json")
            assert all(r["same"] for r in comparisons)
        pos=[d for r in load(p/"COMPARE_True.json") for d in r["comparisons"]]
        assert all(d["choice"] and d["match"] and d["same_argmax"] for d in pos)
        assert max(d["rel_rms"] for d in pos)<.03
        decode[arm]=dict(start=mem["history"][0]["ce"],end=mem["final"],fixed_train_rows=8,
            positions=len(pos),max_gate=max(d["gate"] for d in pos),scalar_replay=True,
            max_rel_rms=max(d["rel_rms"] for d in pos),trace=p.relative_to(ROOT).as_posix())
    for run,files in [("V2_P7_CALENDAR_01",["schedule.py","training.py","routing.py","material.py","short_run.py"]),
                      ("V2_P7_BATCH_01",["batch_generate.py","generate.py","encoding.py","prefix.py","schema.py"])]:
        code=load(ROOT/"output"/run/"PLAN.json")["source_sha256"]
        for f in files:assert code["opex_v2/"+f]==digest(ROOT/"repo/opex_v2"/f)
    tests=subprocess.check_output([sys.executable,"-m","pytest","-q","tests/opex_v2"],cwd=ROOT,text=True)
    audit=dict(contract=checks,short="SHORT_RUNS.json",decode=decode,calendar=load(cal/"DONE.json"),
        examples=list(examples()),tests=tests,causal=causal,gradients={"initial":load(mech/"ZERO.json"),"step2":train},
        frozen=load(mech/"DONE.json")["frozen_sha"],local=branch,
        caveats=["Short runs are pipeline checks only. Fixed examples still show lost identifiers and split names.",
            "SPEED_01 exceeded a 24 GiB cap for a long full batch. Use schedule.width for every arm.",
            "H preserves label cardinality. Natural singletons change only 1363/14065.",
            "Cross-platform bitwise equivalence is not asserted."])
    save(OUT/"INTERFACE_AUDIT.json",audit)
    paths=[OUT/"INTERFACE_AUDIT.json",OUT/"SHORT_RUNS.json",data/"DATA_AUDIT.json",data/"REMOTE_DATA.json",
           ROOT/"output/V2_P1_QUALIFY_03/COMBINED_AUDIT.json",ROOT/"output/V2_P1_REACH_02/REACHABILITY.json"]
    for run in ("SMOKE_01","SMOKE_02","SPEED_01","MECHANISM_01","BATCH_01","CALENDAR_01"):
        d=ROOT/("output/V2_P7_"+run)
        paths.extend(d/k for k in ("PLAN.json","LAUNCH.json","STARTUP.json","COMPLETION.json","RECOVERY.json","RESULTS.tar.gz"))
    for folder in ("repo","tests","tools"):paths.extend((ROOT/folder/"opex_v2").glob("*.py"))
    save(OUT/"MANIFEST.json",{p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    print(digest(OUT/"MANIFEST.json"),tests.strip().splitlines()[-1],len(paths))


if __name__=="__main__":main()
