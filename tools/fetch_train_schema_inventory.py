"""Native TRAIN metadata only; DEV family IDs used solely to verify disjointness."""
import hashlib
import json
from remote_control import ROOT,OLD,remote

out=ROOT/'data/NATIVE_TRAIN_SCHEMA_INVENTORY';assert not out.exists()
code=f'''import json,hashlib
from pathlib import Path
root=Path({OLD!r})/'runs/CYCLE3_DATA_V1';path=root/'OPERATIONS_TRAIN.jsonl';schemas={{}}
dev_families={{r['family_id'] for r in map(json.loads,(root/'DEV.jsonl').read_text().splitlines())}}
for r in map(json.loads,path.read_text().splitlines()):
 assert r['family_id'] not in dev_families
 digest=hashlib.sha256(json.dumps(r['tool'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 schemas[r['family_id'],digest]=dict(family_id=r['family_id'],schema_sha256=digest,tool=r['tool'])
print(json.dumps(dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),schemas=[schemas[k] for k in sorted(schemas)],disjoint_native_dev_families=True)))
'''
result=json.loads(remote(code));out.mkdir();path=out/'SCHEMAS.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'MANIFEST.json').write_text(json.dumps(dict(n_families=len({r['family_id'] for r in result['schemas']}),n_schemas=len(result['schemas']),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    scope='TRAIN schema metadata only; no natural requests or answers exported; family-disjoint from native DEV'),indent=2),encoding='utf-8')
print(json.dumps(dict(families=len({r['family_id'] for r in result['schemas']}),schemas=len(result['schemas']))))
