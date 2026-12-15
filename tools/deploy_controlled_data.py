"""Content-addressed corpus deployment and concrete pilot/full training plans."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,OLD,MODEL,HOST,SCP,remote

folder=ROOT/'data/CONTROLLED_OPS_V1'
digest=hashlib.sha256((folder/'MANIFEST.json').read_bytes()).hexdigest()
destination=REMOTE+'/datasets/controlled_ops_v1_'+digest[:12]
archive=ROOT/'output/R0_ENVIRONMENT/CONTROLLED_OPS_V1.tar.gz'
with tarfile.open(archive,'w:gz') as f:
    for path in sorted(folder.glob('*.json*')):f.add(path,arcname=path.name)
remote_archive='/tmp/ToolOpEx_CONTROLLED_'+digest[:12]+'.tar.gz'
subprocess.run([*SCP,str(archive),HOST+':'+remote_archive],check=True)
code=f'''import pathlib,tarfile,hashlib,json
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
for pilot in (True,False):
    jobs=[]
    for gpu,variant in [('1','schema'),('0','evidence')]:
        args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
              '--data',destination,'--input',variant,'--eval-limit','12' if pilot else '144']
        if pilot:args+=['--steps','2']
        jobs.append(dict(name=variant,gpu=gpu,module='opex.train_controlled',args=args))
    name='R4_'+('PILOT' if pilot else 'INPUT_MATCHED')+'_20261208'
    plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
              purpose='oracle single-field value training; expert input schema vs evidence only',
              dataset_manifest_sha256=digest,source_checkpoint='S20270211_shared FINAL',
              selection='fixed final step; CALIB descriptive; no threshold on effect',
              control='same frozen LoRA+shared composer; experts reset zero; pure LM; RMS-normalized expert inputs')
    (ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json')).write_text(json.dumps(plan,indent=2),encoding='utf-8')
print(receipt)
