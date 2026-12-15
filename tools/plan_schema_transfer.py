import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selection=ROOT/'output/R21_INTERFACE_LR_20261208/SELECTION.json'
paired=[dict(m,cohort='matched_pair',name='pair_'+m['group']+'_'+str(m['seed'])) for m in json.loads(selection.read_text())['models'] if m['interface']=='target_pair']
old=[dict(m,cohort='original_shared',name='joint_shared_'+str(m['seed'])) for m in json.loads((ROOT/'output/R16_TYPE_REPLICATION_20261208/FROZEN_MODELS.json').read_text())['models'] if m['group']=='shared']
models=paired+old;assert len(paired)==9 and len(old)==3
receipt=json.loads((ROOT/'data/SCHEMA_TRANSFER_V1/REMOTE_RECEIPT.json').read_text());jobs=[]
for i,m in enumerate(models):
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt','--experts',m['path'],
          '--data',receipt['path']+'/DEV_SCHEMA_TRANSFER.jsonl']
    if i==0:args+=['--controls']
    jobs.append(dict(name=m['name'],gpu=['1','0'][i%2],module='opex.schema_transfer',args=args))
name='R23_SCHEMA_TRANSFER_20261208'
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,models=models,data=receipt,
          selection_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),purpose='Frozen fresh real-schema/synthetic-request target-only probe; 13 families/24 input groups, no TEST or model selection')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
