"""Read natural TRAIN only. Build transitive groups before any label selection."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "repo"))
from opex_v2.io import digest, fingerprint, load, rows, save


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def signatures(row):
    params = row["tool"]["parameters"]
    yield "request", norm(row["query"])
    if params:
        yield "params", fingerprint(params)
        # Ignore names and field order, require descriptive evidence for this link.
        descriptions = sorted((norm(p["description"]), norm(p["type"])) for p in params.values())
        if sum(len(d) for d, _ in descriptions) >= 40:
            yield "anonymous", fingerprint(descriptions)


def group(data):
    parents = {x["family_id"]:x["family_id"] for x in data}
    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x
    owners = defaultdict(set)
    for row in data:
        family = row["family_id"]
        for sig in signatures(row):
            owners[sig].add(family)
    links = Counter()
    for (kind, _), fs in owners.items():
        if len(fs) > 1:
            links[kind] += 1
            roots = {find(f) for f in fs}
            for root in roots:
                parents[root] = min(roots)
    grouped = defaultdict(list)
    for f in parents:
        grouped[find(f)].append(f)
    group_of = {f: fingerprint(sorted(fs)) for fs in grouped.values() for f in fs}
    return group_of, links


def main(out):
    raw = ROOT / "data/CYCLE3_DATA"
    meta, path = load(raw / "SPLIT.json"), raw / "TRAIN.jsonl"
    assert digest(path) == meta["files"]["TRAIN"]
    data = list(rows(path))
    assert len(data) == len({r["query_id"] for r in data}) == meta["splits"]["TRAIN"]["questions"]
    assert all(r["split"] == "TRAIN" and r["family_id"] == r["tool"]["name"]
               and not r["generator"] and r["source"] == "xlam_function_calling_60k" for r in data)
    groups, links = group(data)
    assert len(groups) == meta["splits"]["TRAIN"]["families"]
    counts = Counter(groups[r["family_id"]] for r in data)
    # Fixed hash order. Take a whole-group prefix nearest to 5% by row count.
    order = sorted(counts, key=lambda g: fingerprint(["v2-d1-split-20261213", g]))
    sizes = [0]
    for g in order:
        sizes.append(sizes[-1]+counts[g])
    cut = min(range(1, len(order)),key=lambda i:abs(20*sizes[i]-len(data)))
    calib = set(order[:cut])
    split = {f: ("CALIB" if g in calib else "TRAIN") for f,g in groups.items()}
    by_split = defaultdict(set)
    parts = Counter()
    declarations = Counter()
    anomalies = []
    assignments = []
    for r in data:
        f = r["family_id"]
        part = split[f]
        by_split[part].update(signatures(r))
        parts[part] += 1
        params = r["tool"]["parameters"]
        declarations.update(p["type"] for p in params.values())
        extra = sorted(r["arguments"].keys()-params.keys())
        if extra:
            anomalies.append(dict(id=r["query_id"], extra=extra, partition=part))
        assignments.append(dict(id=r["query_id"], family=f, group=groups[f],
                                partition=part, source_hash=fingerprint(r)))
    assert not by_split["CALIB"].intersection(by_split["TRAIN"])
    report = dict(source="data/CYCLE3_DATA/TRAIN.jsonl", sha256=digest(path),
                  metadata_sha256=digest(raw / "SPLIT.json"), n=len(data),
                  groups=len(counts), largest_group=max(counts.values()), families=len(groups),
                  links_across_families=links, counts=parts, family_counts=Counter(split.values()),
                  groups_calib=cut, shared_signatures=0, declarations=declarations,
                  extra_keys=anomalies, test_content_accessed=False)
    save(out/"D1_ASSIGNMENTS.jsonl", assignments, lines=True)
    save(out/"D1_INVENTORY.json", report)
    print({k:v for k,v in report.items() if k not in ("extra_keys","declarations")})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
