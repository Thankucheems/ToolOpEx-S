"""Content-addressed role-binding corpus, with a frozen evaluation plan."""
import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,OLD,MODEL,HOST,SCP,remote

folder=ROOT/'data/CONTROLLED_BINDING_V1'
digest=hashlib.sha256((folder/'MANIFEST.json').read_bytes()).hexdigest()
destination=REMOTE+'/datasets/binding_v1_'+digest[:12]
archive=ROOT/'output/R0_ENVIRONMENT/BINDING_V1.tar.gz'
with tarfile.open(archive,'w:gz') as f:
    for name in ('MANIFEST.json','DEV_BINDING.jsonl'):f.add(folder/name,arcname=name)
remote_archive='/tmp/ToolOpEx_BINDING_'+digest[:12]+'.tar.gz'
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
receipt=remote(code)
(folder/'REMOTE_RECEIPT.json').write_text(receipt,encoding='utf-8')
job=dict(name='binding',gpu='1',module='opex.binding_probe',args=[
    '--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
    '--experts',REMOTE+'/runs/R4_INPUT_MATCHED_20261208/evidence/checkpoint_432.pt',
    '--routers',REMOTE+'/runs/R7_ROUTING_20261208/routing','--data',destination+'/DEV_BINDING.jsonl'])
plan=dict(root=REMOTE,run_id='R9_BINDING_20261208',gpus=['1'],minimum_free_mib=16000,jobs=[job],
          purpose='Frozen field-role minimal pairs, equal request token bags verified on actual tokenizer',dataset_manifest_sha256=digest)
(ROOT/'output/R0_ENVIRONMENT/R9_BINDING_20261208_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
print(receipt)
