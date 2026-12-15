import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--deterministic',action='store_true');a=p.parse_args()
name=('R32_SCOPE_DET_PILOT_20261208' if a.pilot else 'R32_SCOPE_DET_20261208') if a.deterministic else ('R32_SCOPE_TRAIN_PILOT_20261208' if a.pilot else 'R32_SCOPE_TRAIN_20261208')
root=ROOT/'output'/name;run=root/'recovered'/name
completion=jr(root/'COMPLETION.json')['completion'];assert completion['exit_code']==0 and all(j['exit_code']==0 for j in completion['jobs'])
plan=jr(root/'PLAN.json');assert len(plan['jobs'])==(6 if a.pilot else 36)
manifest=jr(ROOT/'data/SCOPE_TRAIN_V1/MANIFEST.json');orders={};gains={};reports=[]
pilot_name='R32_SCOPE_DET_PILOT_20261208' if a.deterministic else 'R32_SCOPE_TRAIN_PILOT_20261208'
pilot=ROOT/'output'/pilot_name/'recovered'/pilot_name
for job in plan['jobs']:
    arm=job['name'];folder=run/arm;meta=jr(folder/'LOADED.json');summary=jr(folder/'READOUT.json');gain=jr(folder/'CONSTANT_GAINS.json');order=jr(folder/'ORDER.json')
    updates=read(folder/'UPDATES.jsonl');condition,group,seed,lr=arm.split('_');seed=int(seed)
    assert meta['condition']==condition and meta['grouping']==group and meta['seed']==seed
    assert meta['train_sha256']==manifest['sha256'][condition+'_TRAIN.jsonl'] and meta['core_sha256']==manifest['sha256']['CORE_TRAIN.jsonl']
    assert meta['counts']['TRAIN']==2880 and meta['trainable_parameters']==(3072 if group=='shared' else 6144)
    if a.deterministic:assert meta['deterministic_algorithms'] and meta['cublas_workspace']==':4096:8'
    assert summary['steps']==len(updates)==len(order['indices'])==(2 if a.pilot else 720) and not summary['dev_evaluated']
    assert order['indices']==orders.setdefault(seed,order['indices'])
    expected=gains.setdefault(group,gain['gains'])
    assert all(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8) for x,y in zip(gain['gains'],expected))
    if a.pilot:
        interface=jr(folder/'INTERFACE_CHECK.json');assert interface
        for check in interface:
            assert check['cached_relative_rms']<0.03
            assert check['gradient_norms'][check['bank']]>0 and all(v==0 for i,v in enumerate(check['gradient_norms']) if i!=check['bank'])
    else:
        assert meta['counts']['CALIB']==288
        if seed==20261208 and lr=='low':
            previous=read(pilot/arm/'UPDATES.jsonl')
            for old,new in zip(previous,updates[:2]):
                for key in ('lr','loss','grad_norm_before_clip'):
                    if a.deterministic:assert old[key]==new[key]
                    else:assert math.isclose(old[key],new[key],rel_tol=1e-6,abs_tol=1e-7)
    reports.append(dict(arm=arm,condition=condition,group=group,seed=seed,lr=meta['lr'],
        calib=summary['validation'][-1]['scores']['all'],train_tokens=meta['tokens']['TRAIN'],
        seconds=summary['seconds'],peak_reserved_gib=summary['peak_reserved_gib'],checkpoint_sha256=summary['checkpoint_sha256']))
audit=dict(pilot=a.pilot,deterministic=a.deterministic,common_gains=gains,matched_order=True,reports=reports)
(root/'AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
if not a.pilot:
    selection=root/'SELECTION.json';assert not selection.exists()
    selected=[];scores=defaultdict(lambda:defaultdict(int))
    for r in reports:scores[r['condition']+'/'+r['group']][r['lr']]+=r['calib']['strict_correct']
    for key,sums in scores.items():
        chosen=max(sums,key=lambda lr:(sums[lr],-lr))
        for r in reports:
            if r['condition']+'/'+r['group']==key and r['lr']==chosen:selected.append(r)
    assert len(selected)==18
    selection.write_text(json.dumps(dict(rule='Final epoch CALIB strict-correct sum over three seeds, one LR per condition/group; lower LR on tie',scores=dict(scores),models=selected),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit))
