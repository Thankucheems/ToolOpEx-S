"""Read-only snapshot of the existing 64 DEV rows, never TRAIN/TEST."""
from collections import Counter
import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,remote

dest=ROOT/'data/NATIVE_DEV_PANEL64';assert not dest.exists()
code=f'''import pathlib,json,hashlib
source=pathlib.Path({OLD!r})/'runs/CYCLE3_DATA_V1/DEV.jsonl'
panelpath=pathlib.Path({REMOTE!r})/'runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared/PANEL.json'
panel=json.loads(panelpath.read_text());assert hashlib.sha256(source.read_bytes()).hexdigest()==panel['data_sha256']
rows={{r['query_id']:r for r in map(json.loads,source.read_text().splitlines())}}
print(json.dumps(dict(panel=panel,panel_sha256=hashlib.sha256(panelpath.read_bytes()).hexdigest(),records=[rows[q] for q in panel['query_ids']])))
'''
data=json.loads(remote(code));rows=data.pop('records');assert len(rows)==64
dest.mkdir();content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
(dest/'SOURCE.jsonl').write_text(content,encoding='utf-8')
counts=Counter();unsupported=[]
for row in rows:
    params=row['tool']['parameters'];gold=row['arguments'];counts.update(records=1,schema_fields=len(params),gold_fields=len(gold),empty_gold=not gold)
    for field in gold:
        if field not in params:unsupported.append([row['query_id'],field])
        else:counts['gold_type/'+str(params[field].get('type'))]+=1
data.update(snapshot_sha256=hashlib.sha256((dest/'SOURCE.jsonl').read_bytes()).hexdigest(),counts=dict(counts),gold_outside_schema=unsupported,
            purpose='Existing coverage DEV panel only; no new split, no TEST access')
(dest/'MANIFEST.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(counts=dict(counts),gold_outside_schema=unsupported)))
