"""One project-wide GPU controller, max two physical devices, exit-driven workers."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from .io_utils import write


def start_ticks(pid):
    text=Path('/proc',str(pid),'stat').read_text()
    return text[text.rfind(')')+2:].split()[19]


def orphan_workers(root, current):
    alive=[]
    for path in (root/'runs').glob('*/*/HANDLE.json'):
        if path.parent.parent==current or (path.parent/'EXIT.json').exists():continue
        handle=json.loads(path.read_text())
        pid=handle.get('pid')
        if pid is None:continue
        try:
            stat=Path('/proc',str(pid),'stat').read_text()
            fields=stat[stat.rfind(')')+2:].split()
            if fields[0]!='Z' and fields[19]==str(handle['start_ticks']):
                alive.append(dict(handle,receipt=str(path)))
        except FileNotFoundError:pass
    return alive


def main(plan_path):
    plan=json.loads(Path(plan_path).read_text())
    root=Path(plan['root']).resolve()
    out=Path(plan_path).resolve().parent
    run_id=plan['run_id']
    identity=dict(run_id=run_id,pid=os.getpid(),start_ticks=start_ticks(os.getpid()),uid=os.getuid())
    lock=(root/'SUPERVISOR.lock').open('a+')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        orphans=orphan_workers(root,out)
        if orphans:raise RuntimeError('Unreaped live task workers: '+json.dumps(orphans))
    except Exception as exc:
        write(out/'EXIT.json',dict(identity,exit_code=1,error=repr(exc),jobs=[],finished_at=time.time()))
        return 1
    devices=plan['gpus']
    assert 1<=len(set(devices))<=2 and len(devices)==len(set(devices))
    assert all(str(g).isdigit() for g in devices)
    assert set(str(j['gpu']) for j in plan['jobs'])<=set(map(str,devices))
    write(out/'HANDLE.json',dict(identity,gpus=devices))
    failed=threading.Event();results=[];result_lock=threading.Lock()

    def worker(gpu):
        for job in [j for j in plan['jobs'] if str(j['gpu'])==str(gpu)]:
            if failed.is_set():
                break
            available=subprocess.check_output(['nvidia-smi','--id='+str(gpu),
                '--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip()
            index,uuid,free=map(str.strip,available.split(','))
            if int(free)<plan.get('minimum_free_mib',16000):
                raise RuntimeError('Insufficient free memory: '+available)
            dest=out/job['name'];dest.mkdir(exist_ok=False)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=plan.get('code_path',str(root/'repo')),
                     OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
            cmd=[sys.executable,'-m',job.get('module','opex.diagnose'),*job['args'],'--out',str(dest)]
            with (dest/'worker.log').open('x') as log:
                process=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                receipt=dict(name=job['name'],pid=process.pid,start_ticks=start_ticks(process.pid),
                             uid=os.getuid(),gpu_index=index,gpu_uuid=uuid,command=cmd,run_id=run_id)
                write(dest/'HANDLE.json',receipt)
                code=process.wait()  # Kernel process-exit wait; never poll progress or GPU.
            receipt.update(exit_code=code)
            write(dest/'EXIT.json',receipt)
            with result_lock:results.append(receipt)
            if code:
                failed.set()

    error=None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as executor:
            futures=[executor.submit(worker,g) for g in devices]
            for future in futures:
                future.result()
    except Exception as exc:
        error=repr(exc)
    code=int(bool(error) or any(r['exit_code'] for r in results) or len(results)!=len(plan['jobs']))
    write(out/'EXIT.json',dict(identity,exit_code=code,error=error,jobs=results,finished_at=time.time()))
    return code


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1]))
