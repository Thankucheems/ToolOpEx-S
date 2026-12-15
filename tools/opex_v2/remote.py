"""V2-only deployment. Keep the project-wide lock, event and identity contract."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"repo"))
from opex_v2.io import digest, load, save

HOST = "<SERVER_USER>@<SERVER_HOST>"
OPTIONS = ["-o","BatchMode=yes","-o","ConnectTimeout=35","-o","ServerAliveInterval=30",
           "-o","ServerAliveCountMax=6"]
SSH = ["ssh",*OPTIONS,"-p","<SERVER_PORT>",HOST]
SCP = ["scp",*OPTIONS,"-P","<SERVER_PORT>"]
REMOTE = "/user_home/<SERVER_USER>/Project/PaperMaker/ToolOpEx_Codex_20261207"
PYTHON = "/opt/anaconda3/bin/python"


def remote(src):
    cmd = [*SSH,"env","CUDA_VISIBLE_DEVICES=","HF_HUB_OFFLINE=1",PYTHON,"-"]
    r = subprocess.run(cmd,input=src,encoding="utf-8",capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-4000:])
    return json.loads(r.stdout)


def bundle(path):
    entries = {}
    for src in sorted((ROOT/"repo/opex_v2").rglob("*.py")):
        entries[src.relative_to(ROOT/"repo").as_posix()] = src
    for f in ("supervisor.py","io_utils.py","events.py"):
        entries["controller/"+f] = ROOT/"repo/opex"/f
    with tarfile.open(path,"x:gz") as t:
        for k,v in entries.items():
            t.add(v,arcname=k)
    return {k:digest(v) for k,v in entries.items()}


def bootstrap():
    # Real Linux child exit events and stale PID/reception verification. CPU only.
    dest = ROOT/"output"/("V2_EVENTS_"+uuid.uuid4().hex[:10])
    dest.mkdir()
    hashes = bundle(dest/"CODE.tar.gz")
    handle = REMOTE+"/"+dest.name+".tar.gz"
    subprocess.run([*SCP,str(dest/"CODE.tar.gz"),HOST+":"+handle],check=True)
    src = f"""
from pathlib import Path
import os,tempfile,sys,tarfile,hashlib,subprocess,json
root=Path({REMOTE!r})
archive=Path({handle!r})
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={digest(dest/'CODE.tar.gz')!r}
with tempfile.TemporaryDirectory(dir=root) as name:
    folder=Path(name)
    with tarfile.open(archive) as t:t.extractall(folder,filter='data')
    for k,v in {hashes!r}.items():assert hashlib.sha256((folder/k).read_bytes()).hexdigest()==v
    sys.path.insert(0,name)
    from controller.events import wait
    from controller.supervisor import start_ticks
    from controller.io_utils import write
    results=[]
    for code in (0,1):
        run=folder/str(code)
        run.mkdir()
        p=subprocess.Popen([sys.executable,'-c', '''import os,sys,time
from pathlib import Path
from controller.io_utils import write
from controller.supervisor import start_ticks
time.sleep(0.5)
write(Path(sys.argv[1])/'EXIT.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),exit_code=int(sys.argv[2]),run_id=sys.argv[2]))
sys.exit(int(sys.argv[2]))''',str(run),str(code)],cwd=name)
        write(run/'LAUNCH.json',dict(pid=p.pid,start_ticks=start_ticks(p.pid),run_id=str(code)))
        receipt=wait(run)
        assert p.wait()==receipt['completion']['exit_code']==code
        assert wait(run)['completion']==receipt['completion']
        results.append(receipt)
    print(json.dumps(dict(results=results,visible=os.environ['CUDA_VISIBLE_DEVICES'])))
archive.unlink()
"""
    result = remote(src)
    save(dest/"EVENT_AUDIT.json",dict(result,files=hashes))
    print(dest.name,result)


def run_path(name):
    if not re.fullmatch(r"V2_[A-Za-z0-9_]+",name):
        raise ValueError(name)
    return ROOT/"output"/name


def submit(plan):
    name = plan["run_id"]
    dest = run_path(name)
    assert len(set(plan["gpus"]))==len(plan["gpus"]) in (1,2)
    assert all(type(i) is int and 0<=i<4 for i in plan["gpus"])
    assert plan["minimum_free_mib"]>=16000 and plan["jobs"]
    assert len(set(j["name"] for j in plan["jobs"]))==len(plan["jobs"])
    for j in plan["jobs"]:
        assert re.fullmatch(r"[a-zA-Z0-9_]+",j["name"])
        assert j["gpu"] in plan["gpus"] and j["module"].startswith("opex_v2.")
    dest.mkdir()
    plan.update(root=REMOTE,source_sha256=bundle(dest/"CODE.tar.gz"))
    save(dest/"PLAN.json",plan)
    remote_archive = REMOTE+"/"+name+"_"+uuid.uuid4().hex+".tar.gz"
    subprocess.run([*SCP,str(dest/"CODE.tar.gz"),HOST+":"+remote_archive],check=True)
    receipt = remote(f"""
import os,json,sys,hashlib,subprocess,tarfile
from pathlib import Path
root=Path({REMOTE!r})
plan={plan!r}
out=root/'runs'/plan['run_id']
out.mkdir()
code=out/'CODE'
archive=Path({remote_archive!r})
assert hashlib.sha256(archive.read_bytes()).hexdigest()=={digest(dest/'CODE.tar.gz')!r}
with tarfile.open(archive) as t:t.extractall(code,filter='data')
archive.unlink()
for k,v in plan['source_sha256'].items():assert hashlib.sha256((code/k).read_bytes()).hexdigest()==v
plan['code_path']=str(code)
(out/'PLAN.json').write_text(json.dumps(plan,indent=2))
sys.path.insert(0,str(code))
from controller.supervisor import start_ticks
from controller.io_utils import write
env=dict(os.environ,PYTHONPATH=str(code),CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='0',PYTHONUNBUFFERED='1',CUDA_DEVICE_ORDER='PCI_BUS_ID')
with (out/'supervisor.log').open('x') as log:
    p=subprocess.Popen([sys.executable,'-m','controller.supervisor',str(out/'PLAN.json')],
        cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    identity=dict(run_id=plan['run_id'],pid=p.pid,start_ticks=start_ticks(p.pid),uid=os.getuid(),gpus=plan['gpus'])
    write(out/'LAUNCH.json',identity)
    print(json.dumps(identity))
""")
    save(dest/"LAUNCH.json",receipt)
    print(receipt,flush=True)


def verify(name):
    dest = run_path(name)
    plan = load(dest/"PLAN.json")
    first = [next(j["name"] for j in plan["jobs"] if j["gpu"]==g) for g in plan["gpus"]]
    startup = remote(f"""
import ctypes,json,os,select,subprocess
from pathlib import Path
folder=Path({REMOTE!r})/'runs'/{name!r}
lib=ctypes.CDLL(None,use_errno=True)
fd=lib.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
assert fd>=0
def watch(path):
    assert lib.inotify_add_watch(fd,os.fsencode(path),0x8|0x80|0x100)>=0
watch(folder)
def wait_for(file):
    while not file.exists() and not (folder/'EXIT.json').exists() and not (file.parent/'EXIT.json').exists():
        select.select([fd],[],[])
        os.read(fd,65536)
def read(path):
    return json.loads(path.read_text()) if path.exists() else None
info=dict(launch=read(folder/'LAUNCH.json'),workers={{}})
for arm in {first!r}:
    d=folder/arm
    wait_for(d)
    if d.exists():
        watch(d)
        wait_for(d/'LOADED.json')
    info['workers'][arm]=dict(handle=read(d/'HANDLE.json'),loaded=read(d/'LOADED.json'),exit=read(d/'EXIT.json'))
info['supervisor']=read(folder/'HANDLE.json')
info['exit']=read(folder/'EXIT.json')
info['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader'],text=True)
print(json.dumps(info))
""")
    save(dest/"STARTUP.json",startup)
    assert startup["launch"]==load(dest/"LAUNCH.json")
    for arm,record in startup["workers"].items():
        h,r = record["handle"],record["loaded"]
        print(arm,h and h["pid"],h and h["gpu_uuid"],r and r["uuid"],r and r["trainable"])
        if r:
            assert h["gpu_uuid"].removeprefix("GPU-")==r["uuid"].removeprefix("GPU-")
            assert str(r["device"])==str(h["gpu_index"]) and r["visible"]==1


def watch(name):
    dest = run_path(name)
    run = REMOTE+"/runs/"+name
    receipt = remote(f"""
from pathlib import Path
import json,sys
folder=Path({run!r})
sys.path.insert(0,str(folder/'CODE'))
from controller.events import wait
print(json.dumps(dict(launch=json.loads((folder/'LAUNCH.json').read_text()),**wait(folder))))
""")
    if not (dest/"LAUNCH.json").exists():
        save(dest/"LAUNCH.json",receipt["launch"])
    assert load(dest/"LAUNCH.json")==receipt["launch"]
    if not (dest/"COMPLETION.json").exists():
        save(dest/"COMPLETION.json",receipt)
    assert load(dest/"COMPLETION.json")==receipt
    print(name,receipt["completion"]["exit_code"],receipt["completion"].get("error"))


def recover(name):
    dest = run_path(name)
    receipt = load(dest/"COMPLETION.json")
    run = REMOTE+"/runs/"+name
    archive = REMOTE+"/"+name+"_results.tar.gz"
    meta = remote(f"""
import json,tarfile,hashlib
from pathlib import Path
run=Path({run!r})
assert json.loads((run/'EXIT.json').read_text())=={receipt['completion']!r}
with tarfile.open({archive!r},'w:gz') as t:
    t.add(run,arcname=run.name,filter=lambda x:None if x.name.endswith(('.pt','.safetensors','.bin','.pyc')) else x)
with open({archive!r},'rb') as f:print(json.dumps(dict(sha256=hashlib.file_digest(f,'sha256').hexdigest())))
""")
    path = dest/"RESULTS.tar.gz"
    subprocess.run([*SCP,HOST+":"+archive,str(path)],check=True)
    assert digest(path)==meta["sha256"]
    with tarfile.open(path) as f:
        f.extractall(dest/"recovered",filter="data")
    folder = dest/"recovered"/name
    assert load(folder/"EXIT.json")==receipt["completion"]
    plan = load(folder/"PLAN.json")
    assert all(plan[k]==v for k,v in load(dest/"PLAN.json").items())
    assert all(digest(folder/"CODE"/k)==v for k,v in plan["source_sha256"].items())
    if not (dest/"RECOVERY.json").exists():
        save(dest/"RECOVERY.json",meta)
    print(name,meta)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["bootstrap","submit","verify","watch","recover"])
    parser.add_argument("arg",nargs="?")
    args=parser.parse_args()
    if args.action=="bootstrap":bootstrap()
    elif args.action=="submit":submit(load(args.arg))
    elif args.action=="verify":verify(args.arg)
    elif args.action=="watch":watch(args.arg)
    else:recover(args.arg)
