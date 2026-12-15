import argparse
import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,HOST,SCP,remote

p=argparse.ArgumentParser();p.add_argument('--folder',choices=['DEMAND_SCOPE_V1R1','DEMAND_SCOPE_V2'],default='DEMAND_SCOPE_V1R1');args=p.parse_args()
folder=ROOT/'data'/args.folder;digest=hashlib.sha256((folder/'MANIFEST.json').read_bytes()).hexdigest()
destination=REMOTE+'/datasets/'+args.folder.lower()+'_'+digest[:12]
archive=ROOT/'output/R0_ENVIRONMENT'/(args.folder+'.tar.gz')
with tarfile.open(archive,'w:gz') as f:
    for name in ('MANIFEST.json','TRAIN.jsonl','CALIB.jsonl','DEV.jsonl'):f.add(folder/name,arcname=name)
remote_archive='/tmp/ToolOpEx_DEMAND_'+digest[:12]+'.tar.gz'
subprocess.run([*SCP,str(archive),HOST+':'+remote_archive],check=True)
code=f'''import pathlib,tarfile,json,hashlib
out=pathlib.Path({destination!r})
if not out.exists():
 out.mkdir(parents=True)
 with tarfile.open({remote_archive!r}) as f:f.extractall(out,filter='data')
assert hashlib.sha256((out/'MANIFEST.json').read_bytes()).hexdigest()=={digest!r}
manifest=json.loads((out/'MANIFEST.json').read_text())
assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in manifest['sha256'].items())
print(json.dumps({{'path':str(out),'manifest_sha256':{digest!r}}}))
'''
receipt=remote(code);(folder/'REMOTE_RECEIPT.json').write_text(receipt,encoding='utf-8');print(receipt)
