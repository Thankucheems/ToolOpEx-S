import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,HOST,SCP,remote

folder=ROOT/'data/FRESH_DEMAND_V1';digest=hashlib.sha256((folder/'MANIFEST.json').read_bytes()).hexdigest()
destination=REMOTE+'/datasets/fresh_demand_v1_'+digest[:12];archive=ROOT/'output/R0_ENVIRONMENT/FRESH_DEMAND_V1.tar.gz'
with tarfile.open(archive,'w:gz') as f:
    for name in ('MANIFEST.json','DEV_FRESH.jsonl'):f.add(folder/name,arcname=name)
    f.add(ROOT/'output/R27_FRESH_DEMAND_DESIGN_20261208/FROZEN_MODELS.json',arcname='FROZEN_MODELS.json')
remote_archive='/tmp/ToolOpEx_FRESH_'+digest[:12]+'.tar.gz';subprocess.run([*SCP,str(archive),HOST+':'+remote_archive],check=True)
code=f'''import pathlib,tarfile,json,hashlib
out=pathlib.Path({destination!r})
if not out.exists():
 out.mkdir(parents=True)
 with tarfile.open({remote_archive!r}) as f:f.extractall(out,filter='data')
assert hashlib.sha256((out/'MANIFEST.json').read_bytes()).hexdigest()=={digest!r}
m=json.loads((out/'MANIFEST.json').read_text())
assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in m['sha256'].items())
assert hashlib.sha256((out/'FROZEN_MODELS.json').read_bytes()).hexdigest()==m['frozen_candidates_sha256']
print(json.dumps({{'path':str(out),'manifest_sha256':{digest!r}}}))
'''
receipt=remote(code);(folder/'REMOTE_RECEIPT.json').write_text(receipt,encoding='utf-8');print(receipt)
