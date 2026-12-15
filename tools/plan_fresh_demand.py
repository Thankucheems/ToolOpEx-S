import json
from remote_control import ROOT,REMOTE,OLD,MODEL

name='R27_FRESH_DEMAND_20261208';frozen=json.loads((ROOT/'output/R27_FRESH_DEMAND_DESIGN_20261208/FROZEN_MODELS.json').read_text())
data=json.loads((ROOT/'data/FRESH_DEMAND_V1/REMOTE_RECEIPT.json').read_text());jobs=[]
for i,m in enumerate(frozen['models']):
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
        '--experts',m['path'],'--data',data['path']+'/DEV_FRESH.jsonl']
    if i==0:args+=['--anchor']
    jobs.append(dict(name='pair_'+m['group']+'_'+str(m['seed']),gpu=['1','0'][i%2],module='opex.fresh_demand_probe',args=args))
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,data=data,frozen=frozen,
          purpose='Frozen candidate matrix on fresh paired target requests; positive/negative and direct/distractor; first anchor 32 live-policy checks; no TEST')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
