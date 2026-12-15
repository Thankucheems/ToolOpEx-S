import json
from remote_control import ROOT

old=json.loads((ROOT/'output/R25_DEMAND_ROUTER_20261208/PLAN.json').read_text())
data=json.loads((ROOT/'data/DEMAND_SCOPE_V2/REMOTE_RECEIPT.json').read_text());name='R26_SCHEMA_DEMAND_20261208'
args=list(old['jobs'][0]['args']);args[args.index('--data')+1]=data['path']
plan=dict(old,run_id=name,data=data,jobs=[dict(old['jobs'][0],args=args)],
          purpose='Same demand router recipe with additional paired positive/negative target demands on family-disjoint native TRAIN schemas; fixed expert replay; no TEST')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
