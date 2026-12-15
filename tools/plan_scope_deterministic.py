import argparse
import json
from remote_control import ROOT

p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
original='R32_SCOPE_TRAIN_PILOT_20261208' if a.pilot else 'R32_SCOPE_TRAIN_20261208'
name='R32_SCOPE_DET_PILOT_20261208' if a.pilot else 'R32_SCOPE_DET_20261208'
plan=json.loads((ROOT/'output'/original/'PLAN.json').read_text());plan['run_id']=name
for job in plan['jobs']:
    job['args']+=['--deterministic']
    # Keep the exact original common-core gains in both deterministic phases.
    if a.pilot:
        group=job['name'].split('_')[1]
        job['args']+=['--gains',plan['root']+'/runs/R32_SCOPE_TRAIN_PILOT_20261208/A_'+group+'_20261208_low/CONSTANT_GAINS.json']
plan['purpose']='Deterministic counterpart of unchanged R32 factorial; same data, gains, orders, LR/seed grid and CALIB selection; no DEV access'
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
