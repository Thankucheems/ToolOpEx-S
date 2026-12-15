"""Freeze P8 candidate definitions and allocate a named subset to one or two devices."""
import argparse
from pathlib import Path
from remote import ROOT,REMOTE
from verify_contract import verify
from opex_v2.io import digest,load,save,fingerprint
from opex_v2.material import ARMS

OUT=ROOT/"output/V2_P8_PLANS"
DATA=ROOT/"data/TOOLOPEX_V2/v1"
P7="e691833d8e8e40066ed5dddf69f16c9f58872e534d92f15d0f08284579075080"
MAIN=["B0","B1","B2","E","I"]
AUX=["R","H","B1_Aux"]


def registration(recipe,aux=False):
    verify()
    path=ROOT/"output/V2_P7_INTERFACE_01/MANIFEST.json"
    assert digest(path)==P7
    for k,h in load(path).items():assert digest(ROOT/k)==h,k
    proto=load(DATA/"contracts/PROTOCOL.json")
    training=proto["training"]
    meta=load(ROOT/"output/V2_P7_DATA_01/REMOTE_DATA.json")
    env=load(ROOT/"output/V2_P0_20261213/ENV_SYSTEM.json")
    core={p.name:digest(p) for p in (ROOT/"repo/opex_v2").glob("*.py") if p.name in
        ("training.py","material.py","schedule.py","routing.py","baseline.py","encoding.py","generate.py",
         "batch_generate.py","prefix.py","schema.py","short_run.py","io.py")}
    spec=dict(recipe=recipe,freeze=P7,seeds=training["confirmation_seeds"],calib_seeds=training["paired_seeds"],
        arms=AUX if aux else MAIN,lr=training["lr"],model_files=env["files"],packages=env["packages"],
        core=core,manifest=meta["files"]["train/MANIFEST.json"],selection=proto["selection"],
        calib={p:meta["files"]["calib/"+p+".examples.jsonl"] for p in ("native","synthetic")},
        evaluation="greedy structured 512, visible-length batches <=8 and <=4608 prefill tokens unless singleton",
        schedule="epoch 2 only, effective batch 8, shape-only widths 1/2/4/8, partial epoch tail retained")
    f=OUT/(recipe+("_aux" if aux else "_main")+".json")
    if f.exists():assert spec==load(f)
    else:save(f,spec)
    return spec,env["model"],meta["root"]


def main(args):
    spec,model,data=registration(args.recipe,args.aux)
    assert 1<=len(set(args.devices))==len(args.devices)<=2
    assert len(args.jobs)>=len(args.devices)
    jobs=[]
    caps=args.caps or [args.cap]*len(args.devices)
    assert len(caps)==len(args.devices)
    for i,entry in enumerate(args.jobs):
        arm,seed,lr=entry.split("-",2)
        assert arm in spec["arms"] and int(seed) in spec["seeds"] and float(lr) in spec["lr"]
        if int(seed) not in spec["calib_seeds"]:
            selected=load(OUT/(args.recipe+"_"+arm+"_SELECTION.json"))
            assert selected["lr"]==float(lr) and selected["registration"]==fingerprint(spec)
        label=arm+"_"+seed+"_"+str(round(float(lr)*1e5))
        cmd=["--model",model,"--data",data,"--arm",arm,"--seed",seed,"--lr",lr,
             "--cap",str(caps[i%len(caps)]),"--recipe",args.recipe,"--registration",fingerprint(spec)]
        if args.resume and i==0:
            parent=ROOT/"output"/args.resume
            assert load(parent/"COMPLETION.json")["completion"]["exit_code"]!=0
            src=parent/"recovered"/args.resume/label
            assert load(src/"EXIT.json")["exit_code"]!=0
            state=sorted(src.glob("STATE_*.json"))[-1-args.previous]
            assert load(src/"CONTRACT.json")["arm"]==arm
            cmd+=["--resume",REMOTE+"/runs/"+args.resume+"/"+label+"/"+state.name,"--resume-sha",digest(state)]
        jobs.append(dict(name=label,gpu=args.devices[i%len(args.devices)],module="opex_v2.fit",args=cmd))
    record=dict(run_id=args.run_id,jobs=jobs,gpus=args.devices,minimum_free_mib=min(caps)+3072,
        registration=spec,resume=args.resume,purpose="Phase 1 original-base training and constrained CALIB only")
    save(OUT/(args.run_id+".json"),record)
    print(args.run_id,fingerprint(spec),[j["name"] for j in jobs])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("run_id")
    a.add_argument("jobs",nargs="+")
    a.add_argument("--devices",type=int,nargs="+",required=True)
    a.add_argument("--cap",type=int,default=20480)
    a.add_argument("--caps",type=int,nargs="+")
    a.add_argument("--recipe",choices=["Augmented","Natural"],default="Augmented")
    a.add_argument("--aux",action="store_true")
    a.add_argument("--resume")
    a.add_argument("--previous",type=int,default=0)
    main(a.parse_args())
