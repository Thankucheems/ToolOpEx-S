"""Read-only verification of the original freeze and every approved amendment."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.io import digest,load

P0="2f4a88fd50b43a03ca12bb26d229831830e55dfdf7da20a158e9d754f4f39029"
A2="0a09e0780b6c8d6caa87dcde19850d8b02db7a93e5d2c6cbfc408429860afd99"


def verify():
    output=ROOT/"output/V2_P0_20261213"
    base=ROOT/"data/TOOLOPEX_V2/v1"
    contracts=base/"contracts"
    p=output/"P0_MANIFEST.json"
    assert digest(p)==P0
    evidence=load(p)
    for name,sha in evidence.items():assert digest(ROOT/name)==sha,name
    train=load(output/"D1_INVENTORY.json")
    assert digest(ROOT/train["source"])==train["sha256"]
    env=load(output/"ENV_SYSTEM.json")
    for name in ("tokenizer.json","tokenizer_config.json"):
        assert digest(ROOT/".local/opex_v2/tokenizer"/name)==env["files"][name]
    a1=contracts/"AMENDMENT_01.json"
    a2=contracts/"AMENDMENT_02.json"
    assert {f.relative_to(ROOT).as_posix() for f in contracts.glob("*.json") if f not in (a1,a2)}=={
        k for k in evidence if k.startswith("data/TOOLOPEX_V2/v1/contracts/")}
    assert digest(a2)==A2 and load(a2)["previous"]==digest(a1)
    assert load(a1)["parent_sha256"]==digest(contracts/"PROTOCOL.json")
    assert digest(ROOT/load(a1)["evidence"])==load(a1)["evidence_sha256"]
    assert load(a2)["manifest"]==digest(base/"natural_v2/MANIFEST.json")
    return dict(p0=P0,original_files=len(evidence),amendment_01=digest(a1),amendment_02=A2)


if __name__=="__main__":print(verify())
