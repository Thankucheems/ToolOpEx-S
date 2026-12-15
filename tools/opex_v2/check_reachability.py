"""Offline schema reachability on the original natural TRAIN only."""
from pathlib import Path
import sys
from collections import Counter, defaultdict

root = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"repo"))
from opex_v2.io import rows, save, digest, load
from opex_v2.encoding import Codec,serialize
from opex_v2.schema import score
from opex_v2.prefix import Invalid

def main(out):
    codec = Codec(root/".local/opex_v2/tokenizer")
    path = root/"data/CYCLE3_DATA/TRAIN.jsonl"
    base = root/"output/V2_P0_20261213"
    assert digest(path) == load(base/"D1_INVENTORY.json")["sha256"]
    split = {r["id"]:r["partition"] for r in rows(base/"D1_ASSIGNMENTS.jsonl")}
    counts = defaultdict(Counter)
    warnings = Counter()
    maximum = Counter()
    issues = []
    for r in rows(path):
        uid, gold = r["query_id"],r["arguments"]
        part = split[uid]
        summary = counts[part]
        summary["total"] += 1
        prompt = codec.prompt(r["tool"],r["query"])
        warnings.update(w[1] for w in prompt.warnings)
        ids = codec.answer(gold)
        n = len(prompt.ids)+len(ids)
        maximum["total"] = max(maximum["total"],n)
        maximum["answer"] = max(maximum["answer"],len(ids))
        gold_ok = score(serialize(gold),gold,prompt.spec)["correct"]
        reason = []
        if not gold_ok:
            reason.append("gold_schema_conflict")
        if n>4096 or len(ids)>512:
            reason.append("length")
        try:
            trace = codec.trajectory(prompt,ids)
            assert all(field is not None for path_,field,_ in trace if path_ is not None)
            if not gold_ok:
                reason.append("accepted_conflict")
        except (ValueError,Invalid) as e:
            if gold_ok:
                reason.append("rejected_valid")
            else:
                summary["rejected_conflict"]+=1
            summary["parser: "+str(e)] += 1
        summary.update(reason or ["ok"])
        if reason:
            issues.append(dict(id=uid,reason=reason,part=part,answer_tokens=len(ids),total=n))
    save(out/"ISSUES.jsonl",issues,lines=True)
    report = dict(counts=counts,warnings=warnings,max_tokens=maximum,
        hashes={f.name:digest(f) for f in (root/"repo/opex_v2").glob("*.py")})
    save(out/"REACHABILITY.json",report)
    print(counts,warnings,maximum)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
