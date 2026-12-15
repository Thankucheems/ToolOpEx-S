"""Join only explicitly successful jobs, including a partial prior batch."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.io import load,save,fingerprint

def main():
    summary,source,initial,fixtures = {},set(),set(),set()
    for name in ("V2_P1_QUALIFY_02","V2_P1_QUALIFY_03"):
        run = ROOT/"output"/name
        folder = run/"recovered"/name
        source.add(fingerprint(load(folder/"PLAN.json")["source_sha256"]))
        completion = load(run/"COMPLETION.json")["completion"]
        assert completion == load(folder/"EXIT.json")
        if completion["exit_code"]:
            assert name.endswith("02") and "Insufficient free memory" in completion["error"]
        for job in completion["jobs"]:
            assert job["exit_code"]==0
            arm = job["name"]
            d = folder/arm
            assert arm not in summary
            meta = load(d/"LOADED.json")
            assert meta["dtype"]=="torch.float32" and not meta["tiled"]
            assert meta["visible"]==1 and meta["deterministic"] and meta["template_equal"]
            assert str(meta["uuid"]).removeprefix("GPU-")==job["gpu_uuid"].removeprefix("GPU-")
            stats = load(d/"READOUT.json")
            fixtures.add(stats["fixture_hash"])
            u = load(d/"UPDATES.json")
            assert u["initial_diff"]["max_abs"]==0 and len(u["steps"])==2
            initial.add(u["steps"][0]["ce"])
            info = dict(run=name,peak_mib=stats["peak_mib"],seconds=stats["seconds"],
                        parameters=meta["trainable"])
            if arm=="B0":
                assert all(".self_attn." in n and ".lora_" in n for n in meta["names"])
                replay = load(d/"RELOAD.json")
                assert replay["logits"]["max_abs"]==0
                assert replay["replay"]["ids"]==load(d/"GENERATIONS.json")["False"]["ids"]
            for prefix in ("","NESTED_"):
                rows = load(d/(prefix+"PARITY.json"))
                fixture = load(d/(prefix+"FIXTURE.json"))
                assert [r["route"] for r in rows]==fixture["trace"]
                assert [r["token"] for r in rows]==fixture.get("answer",fixture.get("ids"))
                pairs = [r[k] for r in rows for k in ("cache","recompute")]
                err = max(x["rel_rms"] for x in pairs)
                assert err<0.001 and all(x["same_argmax"] for x in pairs)
                for r in rows:
                    assert len(r["layers"])==(8 if r["route"][0] and arm!="B0" else 0)
                    for l in r["layers"].values():
                        assert l["full"]==l["kv"]==l["recompute"]
                info[prefix+"parity"] = dict(n=len(rows),max_rms=err,
                    gate_max=max((l["gate_max"] for r in rows for l in r["layers"].values()),default=0))
            summary[arm] = info
    assert set(summary)=={"B0","B1","B2","E","I"} and len(source)==len(fixtures)==len(initial)==1
    out = ROOT/"output/V2_P1_QUALIFY_03/COMBINED_AUDIT.json"
    save(out,dict(summary=summary,source=source.pop(),initial_ce=initial.pop(),fixture=fixtures.pop()))
    print(summary)

if __name__=="__main__":
    main()
