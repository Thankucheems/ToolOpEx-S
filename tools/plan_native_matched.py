import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selection=ROOT/'output/R21_INTERFACE_LR_20261208/SELECTION.json'
models=[m for m in json.loads(selection.read_text())['models'] if m['interface']=='target_pair']
assert len(models)==9
old=json.loads((ROOT/'output/R18_NATIVE_FIELD_PLAN_20261208/PLAN.json').read_text())
jobs=[dict(old['jobs'][0],name='legacy_replay',gpu='1')]
for i,m in enumerate(models):
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
          '--experts',m['path'],'--data',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl',
          '--panel',REMOTE+'/runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared/PANEL.json',
          '--reference',REMOTE+'/runs/R13_NATIVE_TRANSFER_20261208/native/PREDICTIONS.jsonl',
          '--type-routing','--modes','adapted']
    jobs.append(dict(name='pair_'+m['group']+'_'+str(m['seed']),gpu=['0','1'][i%2],module='opex.native_field_plan',args=args))
name='R24_NATIVE_MATCHED_20261208'
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,models=models,
          selection_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),
          purpose='Nine frozen paired-interface adapters on natural native requests; fixed predicted and diagnostic oracle key plans; type-only routing; unsupported types frozen shared fallback; legacy full-text replay')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
