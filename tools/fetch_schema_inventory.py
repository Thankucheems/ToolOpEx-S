"""Read schema metadata from native DEV, excluding the existing 64-panel families."""
import hashlib
import json
from remote_control import ROOT,OLD,remote

panel=[json.loads(x) for x in (ROOT/'data/NATIVE_DEV_PANEL64/SOURCE.jsonl').read_text(encoding='utf-8').splitlines()]
excluded=sorted({r['family_id'] for r in panel});out=ROOT/'data/NATIVE_SCHEMA_INVENTORY';assert not out.exists()
code=f'''import json,hashlib
from pathlib import Path
path=Path({OLD!r})/'runs/CYCLE3_DATA_V1/DEV.jsonl';schemas={{}};excluded=set({excluded!r})
for r in map(json.loads,path.read_text().splitlines()):
 if r['family_id'] in excluded:continue
 digest=hashlib.sha256(json.dumps(r['tool'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 key=(r['family_id'],digest)
 schemas[key]=dict(family_id=r['family_id'],schema_sha256=digest,tool=r['tool'])
print(json.dumps(dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),schemas=[schemas[k] for k in sorted(schemas)])))
'''
result=json.loads(remote(code));out.mkdir()
path=out/'SCHEMAS.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'MANIFEST.json').write_text(json.dumps(dict(excluded_families=excluded,n_families=len({r['family_id'] for r in result['schemas']}),n_schemas=len(result['schemas']),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    scope='Schema metadata only, native DEV excluding old panel families; no source requests or answers exported'),indent=2),encoding='utf-8')
print(json.dumps(dict(families=len({r['family_id'] for r in result['schemas']}),schemas=len(result['schemas']),excluded=len(excluded))))
