import argparse
import json
from remote_control import ROOT,REMOTE,MODEL,OLD

p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
deployment=json.loads((ROOT/'data/SCOPE_TRAIN_V1/DEPLOY_RECEIPT.json').read_text())
pilot='R32_SCOPE_TRAIN_PILOT_20261208';name=pilot if a.pilot else 'R32_SCOPE_TRAIN_20261208';jobs=[]
for condition in ('A','B','C'):
    for grouping in ('shared','type'):
        for lr in ([3e-6] if a.pilot else [3e-6,3e-5]):
            for seed in ([20261208] if a.pilot else [20261208,20261209,20261210]):
                arm=f'{condition}_{grouping}_{seed}_'+('low' if lr==3e-6 else 'high')
                args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt','--data',deployment['path'],
                    '--condition',condition,'--grouping',grouping,'--lr',str(lr),'--seed',str(seed)]
                if a.pilot:args+=['--steps','2','--verify-interface']
                else:args+=['--gains',REMOTE+'/runs/'+pilot+'/A_'+grouping+'_20261208_low/CONSTANT_GAINS.json']
                jobs.append(dict(name=arm,gpu=['1','0'][len(jobs)%2],module='opex.train_scope',args=args))
assert len(jobs)==(6 if a.pilot else 36)
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
    purpose='Scope coverage factorial A/B/C x shared/type constants x matched learning rates/seeds; common-core gains; TRAIN/CALIB only')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
