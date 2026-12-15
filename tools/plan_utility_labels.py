import argparse
import json
from remote_control import ROOT,REMOTE

p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
old=json.loads((ROOT/'output/R29_BASE_CHAT_20261208/PLAN.json').read_text());baseargs=old['jobs'][0]['args']
model=baseargs[baseargs.index('--model')+1];checkpoint=baseargs[baseargs.index('--checkpoint')+1]
frozen=json.loads((ROOT/'output/R27_FRESH_DEMAND_DESIGN_20261208/FROZEN_MODELS.json').read_text())
models=[m for m in frozen['models'] if m['group']=='semantic'];assert len(models)==3
pilot_name='R30_UTILITY_PILOT_20261208';name=pilot_name if a.pilot else 'R30_UTILITY_LABELS_20261208'
jobs=[]
for index,(arm,m,mode) in enumerate([('shared',models[0],'shared')]+[('semantic_'+str(m['seed']),m,'adapted') for m in models]):
    args=['--model',model,'--checkpoint',checkpoint,'--base-sha256',m['base_sha256'],'--experts',m['path'],'--experts-sha256',m['sha256'],
          '--data',REMOTE+'/datasets/demand_scope_v2_6ab93238a808','--mode',mode]
    if a.pilot:args+=['--pilot']
    else:args+=['--pilot-reference',REMOTE+'/runs/'+pilot_name+'/'+arm+'/PREDICTIONS.jsonl']
    jobs.append(dict(name=arm,gpu=['1','0'][index%2],module='opex.utility_labels',args=args))
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
    purpose='Frozen shared and three semantic adapters generate strict utility supervision on TRAIN/CALIB only; no expert fitting or DEV/TEST reads')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
