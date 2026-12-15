"""Independent local scoring. The GPU worker requires no lineage or panel labels."""
from fractions import Fraction
from collections import defaultdict
from plan_fit import DATA
from opex_v2.io import rows,digest,load,fingerprint
from opex_v2.schema import schema,score


def calibration(path,recipe):
    meta=load(path/"DONE.json")
    parts={}
    for key,rel in [("native","natural_v2/CALIB"),("synthetic","evaluation/CALIB")]:
        src=DATA/rel
        f=src/"examples.jsonl"
        report=path/key/"REPORT.json"
        assert digest(report)==meta["reports"][key]
        cfg=load(report)
        assert cfg["constrained"] and cfg["input_sha"]==digest(f)==recipe["calib"][key]
        g=path/key/"predictions.jsonl"
        assert cfg["predictions_sha"]==digest(g)
        inputs={r["id"]:r for r in rows(f)}
        lineage={r["id"]:r for r in rows(src/"lineage.jsonl")}
        assert inputs.keys()==lineage.keys()
        assert len(inputs)==cfg["n"]=={"native":942,"synthetic":760}[key]
        vals=defaultdict(list)
        for r in rows(g):
            uid=r["id"]
            case=inputs.pop(uid)
            pred=r["prediction"]
            metrics=score(pred["raw"],case["arguments"],schema(case["tool"])[0],capped=pred["finish"]!="eos")
            assert metrics==r["metrics"]
            panel=lineage[uid]["panel"] if key=="synthetic" else "Native"
            vals[panel].append(metrics["correct"])
        assert not inputs
        assert set(vals)==({"Native"} if key=="native" else
                           {"Counterfactual","Atomic","Binding","Identity","Mixed","Composition"})
        parts.update({p:dict(n=len(v),correct=sum(v)) for p,v in vals.items()})
    value=weighted(parts)
    return dict(counts=parts,exact=str(value),score=float(value))


def weighted(parts):
    ratio={k:Fraction(v["correct"],v["n"]) for k,v in parts.items()}
    native=ratio.pop("Native")
    assert len(ratio)==6
    return (native+sum(ratio.values())/6)/2
