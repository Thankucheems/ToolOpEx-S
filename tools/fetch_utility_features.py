"""Recover only the two hash-pinned frozen feature caches needed for R31."""
import hashlib
import json
from pathlib import Path
import subprocess
from remote_control import ROOT,REMOTE,SCP,HOST

out=ROOT/'output/R31_UTILITY_ROUTER_20261208';out.mkdir(exist_ok=True)
cache=out/'features';cache.mkdir(exist_ok=True)
specs=[('R26_FEATURES.pt','R26_SCHEMA_DEMAND_20261208','routing','FEATURES.pt'),
       ('R27_FRESH_FEATURES.pt','R27_FRESH_DEMAND_20261208','pair_semantic_20261208','ROUTING_FEATURES.pt')]
receipts=[]
for filename,run,arm,remote_name in specs:
    meta=ROOT/'output'/run/'recovered'/run/arm/'FEATURES.json';expected=json.loads(meta.read_text())['sha256']
    path=cache/filename;remote=REMOTE+'/runs/'+run+'/'+arm+'/'+remote_name
    if not path.exists():subprocess.run([*SCP,HOST+':'+remote,str(path)],check=True)
    actual=hashlib.sha256(path.read_bytes()).hexdigest();assert actual==expected
    receipts.append(dict(file=filename,sha256=actual,source=remote,metadata_path=str(meta)))
(cache/'RECEIPTS.json').write_text(json.dumps(receipts,indent=2),encoding='utf-8');print(json.dumps(receipts))
