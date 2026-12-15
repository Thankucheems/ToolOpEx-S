"""Two rotating state slots per attempt. Keep immutable receipts and chain failed attempts."""
from pathlib import Path
import os
from .io import digest,load,save,canonical,fingerprint


def journal(engine,out,contract,log):
    log.flush()
    os.fsync(log.fileno())
    part=engine.index
    sequence=len(list(out.glob("STATE_*.json")))
    name=f"slot_{sequence%2}.pt"
    sha=engine.save(out/name,contract)
    meta=dict(step=part,slot=name,sha256=sha,contract=fingerprint(contract),
        log_bytes=log.tell(),log_sha=digest(out/"updates.jsonl"))
    tmp=out/f".state_{part}.pending"
    save(tmp,meta)
    tmp.rename(out/f"STATE_{part:06}.json")
    return meta


def usable(folder):
    for file in sorted(folder.glob("STATE_*.json"),reverse=True):
        r=load(file)
        path=folder/r["slot"]
        if path.is_file() and digest(path)==r["sha256"]:return file
    raise ValueError("no intact checkpoint")


def recover(engine,previous,sha,contract):
    source=Path(previous)
    assert digest(source)==sha
    receipt=load(source)
    assert receipt["contract"]==fingerprint(contract)
    path=source.parent/receipt["slot"]
    assert digest(path)==receipt["sha256"]
    import hashlib
    with (source.parent/"updates.jsonl").open("rb") as log:
        assert hashlib.sha256(log.read(receipt["log_bytes"])).hexdigest()==receipt["log_sha"]
    engine.restore(path,contract)
    assert engine.index==receipt["step"]
    return receipt
