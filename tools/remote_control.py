"""Explicit isolated remote deployment/launch/subscribe/recover. No progress polling."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parents[1]
HOST='<SERVER_USER>@<SERVER_HOST>'
PORT='<SERVER_PORT>'
REMOTE='/user_home/<SERVER_USER>/Project/PaperMaker/ToolOpEx_Codex_20261207'
OLD='/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110'
MODEL='/user_home/<SERVER_USER>/.cache/modelscope/hub/models/LLM-Research/Llama-3___2-3B-Instruct'
PYTHON='/opt/anaconda3/bin/python'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=30',
     '-o','ServerAliveCountMax=6','-p',PORT,HOST]
SCP=['scp','-o','BatchMode=yes','-P',PORT]


def remote(code, timeout=120):
    p=subprocess.run([*SSH,PYTHON,'-'],input=code,text=True,capture_output=True,timeout=timeout)
    if p.returncode:raise RuntimeError(p.stderr+'\n'+p.stdout)
    return p.stdout


def deploy():
    staging=ROOT/'output/R0_ENVIRONMENT';staging.mkdir(exist_ok=True,parents=True)
    bundle=staging/'CODE.tar.gz'
    files=sorted((ROOT/'repo/opex').glob('*.py'))+sorted((ROOT/'repo/operation_pyramid').glob('*.py'))
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with tarfile.open(bundle,'w:gz') as archive:
        for p in files:archive.add(p,arcname=p.relative_to(ROOT).as_posix())
    subprocess.run([*SCP,str(bundle),HOST+':/tmp/ToolOpEx_Codex_CODE.tar.gz'],check=True)
    script=f'''import pathlib,tarfile,hashlib,json,fcntl
root=pathlib.Path({REMOTE!r});root.mkdir(exist_ok=True)
lock=(root/'SUPERVISOR.lock').open('a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
with tarfile.open('/tmp/ToolOpEx_Codex_CODE.tar.gz') as f:f.extractall(root,filter='data')
expected={hashes!r}
assert all(hashlib.sha256((root/k).read_bytes()).hexdigest()==v for k,v in expected.items())
(root/'runs').mkdir(exist_ok=True)
print(json.dumps({{'verified_sources':expected,'root':str(root)}}))
'''
    result=remote(script)
    (staging/'DEPLOY_RECEIPT.json').write_text(result,encoding='utf-8')
    print(result)


def launch(name,limit,arms,seeds,gpus,modes,grad_items,field_items=0):
    assert name.replace('_','').isalnum()
    assert 1<=len(set(gpus))<=2
    jobs=[]
    for seed in seeds:
        for arm in arms:
            run=f'S{seed}_{arm}'
            args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/'+run+'/checkpoint_final.pt',
                  '--data',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl','--arm',arm,'--limit',str(limit),
                  '--grad-items',str(grad_items),'--field-items',str(field_items),'--modes',modes]
            jobs.append(dict(name=run,gpu=gpus[len(jobs)%len(gpus)],args=args))
    plan=dict(root=REMOTE,run_id=name,gpus=gpus,minimum_free_mib=16000,jobs=jobs,
              purpose='fixed-checkpoint mechanism diagnostics; no training or TEST access')
    submit(plan)


def submit(plan):
    name=plan['run_id'];gpus=plan['gpus']
    assert plan['root']==REMOTE and name.replace('_','').isalnum()
    assert 1<=len(set(gpus))<=2 and len(gpus)==len(set(gpus))
    local=ROOT/'output'/name;local.mkdir(exist_ok=False)
    (local/'PLAN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    code=f'''import os,pathlib,json,subprocess,sys,shutil,hashlib
root=pathlib.Path({REMOTE!r});out=root/'runs'/{name!r};out.mkdir(exist_ok=False)
plan=json.loads({json.dumps(json.dumps(plan))})
shutil.copytree(root/'repo',out/'CODE'/'repo',ignore=shutil.ignore_patterns('__pycache__'))
plan['code_path']=str(out/'CODE'/'repo')
plan['source_sha256']={{str(p.relative_to(out/'CODE')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (out/'CODE').rglob('*.py')}}
(out/'PLAN.json').write_text(json.dumps(plan,indent=2))
env=dict(os.environ,PYTHONPATH=plan['code_path'],CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1')
with (out/'supervisor.log').open('x') as log:
 p=subprocess.Popen([sys.executable,'-m','opex.supervisor',str(out/'PLAN.json')],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
t=pathlib.Path('/proc',str(p.pid),'stat').read_text();ticks=t[t.rfind(')')+2:].split()[19]
handle=dict(run_id={name!r},pid=p.pid,start_ticks=ticks,uid=os.getuid(),gpus={gpus!r})
(out/'LAUNCH.json').write_text(json.dumps(handle))
print(json.dumps(handle))
'''
    receipt=remote(code)
    (local/'LAUNCH.json').write_text(receipt,encoding='utf-8')
    print(receipt)


def watch(name):
    code=f"import sys;sys.path.insert(0,{REMOTE!r}+'/repo');from opex.events import wait;import json;print(json.dumps(wait({REMOTE!r}+'/runs/'+{name!r})),flush=True)"
    # No timeout: this process is the event subscription, not a polling loop.
    receipt=remote(code,timeout=None)
    (ROOT/'output'/name/'COMPLETION.json').write_text(receipt,encoding='utf-8')
    print(receipt,flush=True)


def verify_start(name):
    code=f'''import pathlib,json,subprocess
root=pathlib.Path({REMOTE!r})/'runs'/{name!r}
plan=json.loads((root/'PLAN.json').read_text())
files=['HANDLE.json']+[j['name']+'/HANDLE.json' for j in plan['jobs']]+[j['name']+'/LOADED.json' for j in plan['jobs']]
receipts={{f:json.loads((root/f).read_text()) if (root/f).exists() else None for f in files}}
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free','--format=csv,noheader,nounits'],text=True)
print(json.dumps({{'receipts':receipts,'gpu_snapshot':gpu}}))
'''
    receipt=remote(code)
    (ROOT/'output'/name/'STARTUP.json').write_text(receipt,encoding='utf-8')
    print(receipt)


def recover(name):
    path=REMOTE+'/runs/'+name
    bundle='/tmp/ToolOpEx_Codex_'+name+'.tar.gz'
    code=f'''import tarfile,pathlib,json,hashlib
source=pathlib.Path({path!r});assert (source/'EXIT.json').exists()
with tarfile.open({bundle!r},'w:gz') as f:f.add(source,arcname={name!r},filter=lambda info:None if info.name.endswith('.pt') else info)
print(json.dumps({{'sha256':hashlib.sha256(pathlib.Path({bundle!r}).read_bytes()).hexdigest()}}))
'''
    receipt=json.loads(remote(code))
    local=ROOT/'output'/name/'RECOVERY.tar.gz'
    subprocess.run([*SCP,HOST+':'+bundle,str(local)],check=True)
    assert hashlib.sha256(local.read_bytes()).hexdigest()==receipt['sha256']
    # Extract into a separate evidence directory, preserving local PLAN/LAUNCH.
    with tarfile.open(local) as f:f.extractall(ROOT/'output'/name/'recovered',filter='data')
    print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['deploy','launch','watch','recover','verify','submit'])
    p.add_argument('--plan')
    p.add_argument('--name');p.add_argument('--limit',type=int,default=8)
    p.add_argument('--arms',default='shared,experts');p.add_argument('--seeds',default='20270211')
    p.add_argument('--gpus',default='1');p.add_argument('--modes',default='A,shared_fields,soft,predicted,gold_legacy,infer,inclusion,transform')
    p.add_argument('--grad-items',type=int,default=2)
    p.add_argument('--field-items',type=int,default=0)
    a=p.parse_args()
    if a.action=='deploy':deploy()
    elif a.action=='launch':launch(a.name,a.limit,a.arms.split(','),a.seeds.split(','),a.gpus.split(','),a.modes,a.grad_items,a.field_items)
    elif a.action=='watch':watch(a.name)
    elif a.action=='verify':verify_start(a.name)
    elif a.action=='submit':submit(json.loads(Path(a.plan).read_text(encoding='utf-8')))
    else:recover(a.name)
