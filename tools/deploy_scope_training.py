import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,HOST,SCP,remote

source=ROOT/'data/SCOPE_TRAIN_V1';manifest=source/'MANIFEST.json'
digest=hashlib.sha256(manifest.read_bytes()).hexdigest();folder='scope_train_v1_'+digest[:12]
bundle=ROOT/'output/R0_ENVIRONMENT'/(folder+'.tar.gz')
with tarfile.open(bundle,'w:gz') as f:
    for p in source.iterdir():f.add(p,arcname=p.name)
archive_sha=hashlib.sha256(bundle.read_bytes()).hexdigest();archive='/tmp/ToolOpEx_Codex_'+folder+'.tar.gz';target=REMOTE+'/datasets/'+folder
subprocess.run([*SCP,str(bundle),HOST+':'+archive],check=True)
script=f'''import pathlib,hashlib,json,tarfile
archive=pathlib.Path({archive!r});assert hashlib.sha256(archive.read_bytes()).hexdigest()=={archive_sha!r}
target=pathlib.Path({target!r});target.mkdir(exist_ok=False)
with tarfile.open(archive) as f:f.extractall(target,filter='data')
assert hashlib.sha256((target/'MANIFEST.json').read_bytes()).hexdigest()=={digest!r}
manifest=json.loads((target/'MANIFEST.json').read_text())
assert all(hashlib.sha256((target/k).read_bytes()).hexdigest()==v for k,v in manifest['sha256'].items())
print(json.dumps(dict(path=str(target),manifest_sha256={digest!r},archive_sha256={archive_sha!r})))
'''
receipt=remote(script);(source/'DEPLOY_RECEIPT.json').write_text(receipt,encoding='utf-8');print(receipt)
