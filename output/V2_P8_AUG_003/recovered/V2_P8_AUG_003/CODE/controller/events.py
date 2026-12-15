"""Linux completion subscription: inotify + pidfd, no periodic status reads."""
import ctypes
import errno
import fcntl
import json
import os
from pathlib import Path
import select
import sys


def wait(folder):
    folder=Path(folder)
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
    if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1')
    procfd=None
    try:
        if libc.inotify_add_watch(fd,os.fsencode(folder),0x8|0x80)<0:
            raise OSError(ctypes.get_errno(),'inotify_add_watch')
        handle=json.loads((folder/'LAUNCH.json').read_text())
        pidfd_open=getattr(os,'pidfd_open',None)
        if pidfd_open is None and hasattr(libc,'pidfd_open'):
            def pidfd_open(pid):
                result=libc.pidfd_open(pid,0)
                if result<0:
                    code=ctypes.get_errno()
                    if code==errno.ESRCH:raise ProcessLookupError(code,'pidfd_open')
                    raise OSError(code,'pidfd_open')
                return result
        if pidfd_open is None:
            # Some server Python builds omit pidfd_open. A supervisor holds this
            # kernel lock for its lifetime, so flock is an exit event, not polling.
            while not (folder/'HANDLE.json').exists() and not (folder/'EXIT.json').exists():
                select.select([fd],[],[])
                os.read(fd,65536)
            with (folder.parents[1]/'SUPERVISOR.lock').open('r') as lock:
                fcntl.flock(lock,fcntl.LOCK_SH)
                path=folder/'EXIT.json'
                if not path.exists():raise RuntimeError('Supervisor exited without receipt')
                receipt=json.loads(path.read_text())
                assert receipt['run_id']==handle['run_id'] and receipt['pid']==handle['pid']
                assert receipt['start_ticks']==handle['start_ticks']
                return {'event':'completed_kernel_lock','completion':receipt}
        try:procfd=pidfd_open(handle['pid'])
        except ProcessLookupError:pass
        while True:
            path=folder/'EXIT.json'
            if path.exists():
                receipt=json.loads(path.read_text())
                assert receipt['run_id']==handle['run_id'] and receipt['pid']==handle['pid']
                assert receipt['start_ticks']==handle['start_ticks']
                return {'event':'completed','completion':receipt}
            if procfd is None:
                raise RuntimeError('Supervisor exited without receipt')
            ready,_,_=select.select([fd,procfd],[],[])  # Wakes only on a file/process event.
            if fd in ready:os.read(fd,65536)
            if procfd in ready:
                if not path.exists():raise RuntimeError('Supervisor exited without receipt')
    finally:
        os.close(fd)
        if procfd is not None:os.close(procfd)


if __name__=='__main__':
    print(json.dumps(wait(sys.argv[1])),flush=True)
