import argparse
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
receipt=json.loads((ROOT/'data/CONTROLLED_LOCAL_TRAIN_V1/REMOTE_RECEIPT.json').read_text())
jobs=[]
for seed in ((20261208,) if a.pilot else (20261208,20261209,20261210)):
    for interface in ('target_single','target_pair'):
        for group in ('semantic','shared','type'):
            args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
                  '--data',REMOTE+'/datasets/controlled_ops_v1_0ff9a2a112d2','--input','evidence','--expert-form','constant',
                  '--grouping',group,'--seed',str(seed),'--lr','3e-5','--calib-only','--interface',interface]
            if interface=='target_pair':args+=['--paired-data',receipt['path']]
            if a.pilot:args+=['--steps','2','--eval-limit','6','--verify-interface']
            jobs.append(dict(name=interface+'_'+group+'_'+str(seed),gpu=['1','0'][len(jobs)%2],module='opex.train_controlled',args=args))
name='R19_INTERFACE_'+('PILOT' if a.pilot else 'TRAIN')+'_20261208'
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,paired_data=receipt,
          purpose='Target prompt alone versus paired-context local training; identical supervised targets/order; CALIB-only',pilot=a.pilot)
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
