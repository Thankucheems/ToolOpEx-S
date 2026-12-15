"""Deterministic evidence formats. Write new files exclusively."""
from pathlib import Path
import hashlib
import json


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def fingerprint(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def save(path, obj, *, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        if lines:
            for item in obj:
                f.write(canonical(item) + "\n")
        else:
            json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
