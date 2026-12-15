"""Fixed training seeds and final checkpoint; no DEV inference during fitting."""
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

jobs=[]
for seed in (20261208,20261209,20261210):
    for group in ('semantic','shared','type'):
        if seed==20261208 and group!='type':continue
        args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
              '--data',REMOTE+'/datasets/controlled_ops_v1_0ff9a2a112d2','--input','evidence','--expert-form','constant',
              '--grouping',group,'--seed',str(seed),'--lr','3e-5','--calib-only']
        jobs.append(dict(name=group+'_'+str(seed),gpu=['1','0'][len(jobs)%2],module='opex.train_controlled',args=args))
plan=dict(root=REMOTE,run_id='R16_TYPE_REPLICATION_20261208',gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
          reuse={'semantic_20261208':'R8_CONSTANT_20261208/semantic','shared_20261208':'R8_CONSTANT_20261208/shared'},
          purpose='Three paired training orders; fixed final432 lr3e-5; CALIB monitoring only, all seeds reported')
path=ROOT/'output/R0_ENVIRONMENT/R16_TYPE_REPLICATION_20261208_PLAN.json';assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(plan['run_id'])
