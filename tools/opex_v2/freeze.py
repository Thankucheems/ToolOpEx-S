"""Check P0 consistency, pin all inputs, and prohibit silent re-freezing."""
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"repo"))
from opex_v2.io import load, digest, save, rows

base = ROOT/"data/TOOLOPEX_V2/v1/contracts"
out = ROOT/"output/V2_P0_20261213"
p, s, ops = [load(base/f"{key}.json") for key in ("PROTOCOL","SPLIT_PLAN","OPERATORS")]
raw = load(out/"D1_INVENTORY.json")
assert raw["sha256"] == digest(ROOT/raw["source"])
assignments = list(rows(ROOT/s["native"]["assignments"]))
assert Counter(r["partition"] for r in assignments) == s["native"]["counts_before_QA"]
assert len(set(r["id"] for r in assignments)) == len(assignments) == raw["n"]
for key in ("family","group"):
    assert len({(r[key],r["partition"]) for r in assignments}) == len({r[key] for r in assignments})
syn = s["synthetic"]
assert len({d for pool in syn["pools"].values() for d in pool}) == sum(map(len,syn["pools"].values()))
assert set(syn["pools"]) == set(syn["partitions"])
for key,total in (("pilot",400),("training",16000)):
    q = syn[key]
    assert sum(q["D2"])+2*sum(q["D3_pairs"])+sum(q["D4"]) == total
assert set(ops["semantics"]) == {k for v in ops["labels"].values() for k in v}
chains = [tuple(c) for group in syn["held_out_ordered_chains"].values() for c in group]
assert len(set(chains)) == len(chains)
assert all(k in ops["semantics"] for chain in chains for k in chain)
env = load(out/"ENV_SYSTEM.json")
assert env["peft_test"] == [1,3,128] and env["config"]["eos_token_id"] == p["template"]["stop"]
for name in ("tokenizer.json","tokenizer_config.json"):
    assert digest(ROOT/".local/opex_v2/tokenizer"/name) == env["files"][name]
assert p["training"]["paired_seeds"] == p["training"]["confirmation_seeds"][:3]
assert p["conditional"]["rank"]*p["conditional"]["top_k"] == p["arms"]["B1"]["down_rank"]
assert p["conditional"]["rank"]*p["conditional"]["experts"] == p["arms"]["B2"]["down_rank"]
artifacts = [*base.glob("*.json"),*out.glob("D1_*"),out/"ENV_SYSTEM.json",
             ROOT/"docs/TOOLOPEX_V2_PHASE1_PROTOCOL_ZH.md",ROOT/"data/CYCLE3_DATA/SPLIT.json",
             *[ROOT/"tools/opex_v2"/name for name in ("inventory.py","probe_environment.py","freeze.py")],
             ROOT/"repo/opex_v2/io.py",ROOT/"repo/opex_v2/__init__.py"]
manifest = {f.relative_to(ROOT).as_posix():digest(f) for f in artifacts}
path = out/"P0_MANIFEST.json"
if path.exists():
    assert load(path) == manifest, "P0 drift; register a new version"
else:
    save(path,manifest)
print("P0 evidence verified:", len(manifest), digest(path))
