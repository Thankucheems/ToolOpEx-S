"""Read-only checkpoint provenance inventory; does not allocate CUDA."""
import json
from pathlib import Path
from remote_control import remote, OLD, ROOT

code=f'''import pathlib,json,hashlib
root=pathlib.Path({OLD!r})/'runs/OP13_PYRAMID_V1'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
 return h.hexdigest()
rows=[]
for folder in sorted(root.glob('S*')):
 path=folder/'checkpoint_final.pt'
 if not path.exists():continue
 records={{}}
 for name in ('TRAIN.json','SELECTED.json','DONE.json'):
  if (folder/name).exists():records[name]=json.loads((folder/name).read_text())
 rows.append(dict(run=folder.name,path=str(path),bytes=path.stat().st_size,sha256=sha(path),records=records))
print(json.dumps(rows))
'''
result=remote(code,timeout=None)
(ROOT/'output/R0_ENVIRONMENT/CHECKPOINT_PROVENANCE.json').write_text(result,encoding='utf-8')
rows=json.loads(result)
print(json.dumps([{'run':r['run'],'sha256':r['sha256'],'record_keys':list(r['records'])} for r in rows],indent=2))
