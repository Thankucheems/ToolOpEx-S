"""Read-only audit of inherited data; writes a separate, reproducible receipt.

Run from any directory: python tools/audit_takeover.py
No torch, network, checkpoint loading, training, or TEST performance evaluation.
Historical predictions and scores are never overwritten.
"""
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "repo"))
from operation_pyramid import items, scoring

CLASSES = ("base_copy", "infer_symbol", "infer_number", "inclusion_negative",
           "nested_structure", "transform")


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(matrix):
    n = sum(map(sum, matrix))
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        per_class[name] = dict(support=support, predicted=predicted,
                              precision=tp / predicted if predicted else 0.0,
                              recall=tp / support if support else 0.0,
                              f1=2 * tp / (support + predicted) if support + predicted else 0.0)
    return dict(n_fields=n, accuracy=sum(matrix[i][i] for i in range(6)) / n,
                macro_f1_six_classes=sum(x["f1"] for x in per_class.values()) / 6,
                per_class=per_class)


def main():
    # Hand-computed sanity: three perfectly predicted classes, three missed classes.
    toy = [[0] * 6 for _ in range(6)]
    for i in range(6):
        toy[i][i if i < 3 else 0] = 1
    assert abs(metrics(toy)["macro_f1_six_classes"] - 0.4) < 1e-12
    data = ROOT / "data/CYCLE3_DATA"
    manifest = json.loads((data / "SPLIT.json").read_text(encoding="utf-8"))
    split_meta, families, ids = {}, {}, {}
    for split in ("TRAIN", "DEV", "TEST"):
        records = rows(data / f"{split}.jsonl")
        families[split] = {r["family_id"] for r in records}
        ids[split] = {r["query_id"] for r in records}
        split_meta[split] = dict(n=len(records), families=len(families[split]),
                                duplicate_ids=len(records) - len(ids[split]),
                                sha256=digest(data / f"{split}.jsonl"),
                                matches_manifest=digest(data / f"{split}.jsonl") == manifest["files"][split])
    overlaps = {f"{a}/{b}": dict(families=len(families[a] & families[b]),
                                query_ids=len(ids[a] & ids[b]))
                for a, b in (("TRAIN", "DEV"), ("TRAIN", "TEST"), ("DEV", "TEST"))}
    train = rows(data / "OPERATIONS_TRAIN.jsonl")
    val_families = set(random.Random(20261120).sample(sorted({r["family_id"] for r in train}),
                                                    max(20, int(len(families["TRAIN"]) * 0.02))))
    material = dict(n=len(train), constructions=dict(collections.Counter(
        r.get("construction") or "natural" for r in train)),
        families_outside_train=len({r["family_id"] for r in train} - families["TRAIN"]),
        validation_families=len(val_families),
        validation_rows_before_cap=sum(r["family_id"] in val_families for r in train),
        optimization_rows=sum(r["family_id"] not in val_families for r in train))
    dev = {r["query_id"]: r for r in rows(data / "DEV.jsonl")}
    target_audit = collections.Counter()
    for r in dev.values():
        it = items.build_item(r, None)
        for f in it["schema_fields"]:
            dispatch = it["labels"].get(f, {"action": "base_copy"})["action"]
            dispatch = "inclusion_negative" if dispatch == "default_omit" else dispatch
            supervised = dispatch if f in it["fields"] else "inclusion_negative"
            target_audit["fields"] += 1
            target_audit["dispatch_vs_router_target_mismatches"] += dispatch != supervised
            target_audit["filled_routed_as_inclusion_negative"] += f in it["fields"] and dispatch == "inclusion_negative"
    result = dict(client_date="2026-12-07", scope="local artifact audit; no new model inference",
                  splits=split_meta, overlaps=overlaps, material=material,
                  dispatch_targets=dict(target_audit), runs={})
    base = ROOT / "data/OP13_MULTI_SEED"
    for folder in sorted(base.glob("S*_*/")):
        summary = json.loads((folder / "ROUTING.json").read_text())
        matrix = [[0] * 6 for _ in range(6)]
        route_rows = rows(folder / "ROUTING_DEV.jsonl")
        for row in route_rows:
            assert len(row["preds"]) == len(row["golds"])
            for g, p in zip(row["golds"], row["preds"]):
                matrix[g][p] += 1
        assert all(matrix[g][p] == summary["confusion"][gn][pn]
                   for g, gn in enumerate(CLASSES) for p, pn in enumerate(CLASSES))
        run = dict(routing=metrics(matrix), historical_macro_f1=summary["macro_f1"], cells={})
        for cell, filename in (("A", "FINAL_DEV.jsonl"), ("SELECTED", "SELECTED_DEV.jsonl"),
                               ("E", "E_DEV.jsonl"), ("F", "F_DEV.jsonl")):
            predictions = rows(folder / filename)
            assert len(predictions) == len(dev)
            assert {r["query_id"] for r in predictions} == set(dev)
            count = collections.Counter(n=len(predictions))
            for row in predictions:
                rec = dev[row["query_id"]]
                text = row["stream"]["text"]
                schema, gold = rec["tool"]["parameters"], rec["arguments"]
                rescored = scoring.evaluate(text, gold, schema)
                for key in ("semantic", "semantic_raw", "strict", "valid"):
                    count["stored_" + key] += row["result"].get(key, False)
                    count["replay_" + key] += rescored[key]
                    count["mismatch_" + key] += rescored[key] != row["result"].get(key, False)
                count["text_at_400_char_cap"] += len(text) == 400
                gen = scoring.parse_output(text)
                filtered = False
                if gen is not None:
                    kept = {f: v for f, v in gen.items() if f in gold}
                    filtered = scoring.evaluate(json.dumps(kept, ensure_ascii=False), gold, schema)["semantic"]
                count["oracle_filtered_from_saved_text"] += filtered
                count["filter_repairs_vs_stored"] += filtered and not row["result"]["semantic"]
                count["filter_harms_vs_stored"] += row["result"]["semantic"] and not filtered
            run["cells"][cell] = dict(count)
        result["runs"][folder.name] = run
    result["means_percent"] = {}
    for arm in ("shared", "experts"):
        runs = [v for k, v in result["runs"].items() if k.endswith("_" + arm)]
        result["means_percent"][arm] = {
            cell: sum(r["cells"][cell]["stored_semantic"] / r["cells"][cell]["n"] * 100 for r in runs) / len(runs)
            for cell in ("A", "E", "F", "SELECTED")}
        for cell, name in (("A", "Cprime_saved_text"), ("E", "Eprime_saved_text"), ("F", "Fprime_saved_text")):
            result["means_percent"][arm][name] = sum(
                r["cells"][cell]["oracle_filtered_from_saved_text"] / r["cells"][cell]["n"] * 100 for r in runs) / len(runs)
    # Freeze the exact inspected files without copying data or private infrastructure details.
    result["source_sha256"] = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
                               for p in sorted((ROOT / "repo/operation_pyramid").glob("*.py"))}
    result["prediction_sha256"] = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
                                   for p in sorted(base.glob("S*_*/*DEV.jsonl"))}
    result["source_receipts"] = {}
    for filename in ("DESIGN.json", "PLAN.json"):
        receipt = json.loads((ROOT / "data/OP13_KEY_RESULTS" / filename).read_text())
        result["source_receipts"][filename] = {
            "different_sources": [k for k, v in receipt["sources"].items()
                                  if result["source_sha256"]["repo/" + k] != v]}
    result["missing_local_dependencies"] = [p for p in (
        "repo/observability.py", "repo/op_direct", "repo/operation_baselines",
        "repo/op5_rules", "repo/operation_experts") if not (ROOT / p).exists()]
    result["scoring_edge_cases"] = {
        "number_string_strict_equal": scoring.score_strict({"x": 1}, {"x": "1"}),
        "invalid_text_empty_gold": scoring.evaluate("not json", {}, {})}
    destination = ROOT / "docs/audits/2026-12-07/LOCAL_AUDIT.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("splits", "overlaps", "material", "dispatch_targets", "means_percent")}, ensure_ascii=False, indent=2))
    for name, run in result["runs"].items():
        print(name, "macro_f1=", round(run["routing"]["macro_f1_six_classes"], 6),
              "predicted=", {k: v["predicted"] for k, v in run["routing"]["per_class"].items()},
              "replay_mismatches=", {k: v.get("mismatch_semantic", 0) for k, v in run["cells"].items()},
              "text_at_cap=", {k: v.get("text_at_400_char_cap", 0) for k, v in run["cells"].items()})


if __name__ == "__main__":
    main()
