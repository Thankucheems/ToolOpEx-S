"""Immutable composition dataset and a queued, globally two-GPU evaluation plan."""
import hashlib
import json
import subprocess
import tarfile
from remote_control import ROOT,REMOTE,OLD,MODEL,HOST,SCP,remote

folder=ROOT/'data/CONTROLLED_COMPOSITION_V1'
digest=hashlib.sha256((folder/'MANIFEST.json').read_bytes()).hexdigest()
destination=REMOTE+'/datasets/composition_v1_'+digest[:12]
archive=ROOT/'output/R0_ENVIRONMENT/COMPOSITION_V1.tar.gz'
with tarfile.open(archive,'w:gz') as f:
    for path in sorted(folder.glob('*.json*')):f.add(path,arcname=path.name)
remote_archive='/tmp/ToolOpEx_COMPOSITION_'+digest[:12]+'.tar.gz'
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
jobs=[]
for index,(run,arm) in enumerate([('R4_INPUT_MATCHED_20261208','schema'),('R4_INPUT_MATCHED_20261208','evidence'),
                                ('R4_GROUPING_20261208','shared'),('R4_GROUPING_20261208','shuffled')]):
    jobs.append(dict(name=arm,gpu=['1','0'][index%2],module='opex.eval_composition',args=[
        '--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
        '--experts',REMOTE+'/runs/'+run+'/'+arm+'/checkpoint_432.pt','--data',destination+'/DEV_COMPOSITION.jsonl']))
plan=dict(root=REMOTE,run_id='R5_COMPOSITION_20261208',gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
          purpose='Frozen single-field-trained experts on exploratory cross-field compositions',dataset_manifest_sha256=digest)
(ROOT/'output/R0_ENVIRONMENT/R5_COMPOSITION_20261208_PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
print(receipt)
