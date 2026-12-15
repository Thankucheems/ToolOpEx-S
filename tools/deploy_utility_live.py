import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,HOST,SCP,MODEL,OLD,remote

root=ROOT/'output/R31_UTILITY_ROUTER_20261208';source=root/'LIVE_REQUESTS.json'
digest=hashlib.sha256(source.read_bytes()).hexdigest();folder='utility_live_v1_'+digest[:12]
payload=json.loads(source.read_text(encoding='utf-8'));bundle=root/'LIVE_BUNDLE.tar.gz'
with tarfile.open(bundle,'w:gz') as f:
    f.add(source,arcname='LIVE_REQUESTS.json')
    for h in payload['heads']:f.add(root/'heads'/h['name']/'HEAD.pt',arcname='heads/'+h['name']+'.pt')
archive_sha=hashlib.sha256(bundle.read_bytes()).hexdigest();target=REMOTE+'/datasets/'+folder
remote_archive='/tmp/ToolOpEx_Codex_'+folder+'.tar.gz'
subprocess.run([*SCP,str(bundle),HOST+':'+remote_archive],check=True)
code=f'''import pathlib,hashlib,tarfile,json
archive=pathlib.Path({remote_archive!r});assert hashlib.sha256(archive.read_bytes()).hexdigest()=={archive_sha!r}
target=pathlib.Path({target!r});target.mkdir(exist_ok=False)
with tarfile.open(archive) as f:f.extractall(target,filter='data')
assert hashlib.sha256((target/'LIVE_REQUESTS.json').read_bytes()).hexdigest()=={digest!r}
print(json.dumps(dict(path=str(target),requests_sha256={digest!r},archive_sha256={archive_sha!r})))
'''
receipt=remote(code);(root/'LIVE_DEPLOY.json').write_text(receipt,encoding='utf-8');print(receipt)
name='R31_UTILITY_LIVE_20261208';args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
    '--data',target,'--requests-sha256',digest]
plan=dict(root=REMOTE,run_id=name,gpus=['1'],minimum_free_mib=16000,jobs=[dict(name='live',gpu='1',module='opex.utility_live',args=args)],
    purpose='Real utility feature and selected value-stream checks across nine frozen heads and five DEV panels; branch-stratified, no correctness-based sampling')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
