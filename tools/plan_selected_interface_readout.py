import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

source=ROOT/'output/R21_INTERFACE_LR_20261208/SELECTION.json'
models=[m for m in json.loads(source.read_text())['models'] if m['parent']=='R21_INTERFACE_LR_20261208']
if not models:print('All selected models reuse R20; no GPU job required');raise SystemExit(0)
jobs=[]
for i,m in enumerate(models):
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt','--experts',m['path'],
          '--data',REMOTE+'/datasets/controlled_ops_v1_0ff9a2a112d2',
          '--local-composition-data',REMOTE+'/datasets/composition_v1_2627d4561f4b/DEV_COMPOSITION.jsonl',
          '--local-binding-data',REMOTE+'/datasets/binding_v1_c750e5bb0f3e/DEV_BINDING.jsonl',
          '--single-modes','planned,shared,no_prefix' if i==0 else 'planned',
          '--local-modes','target_planned,target_shared,no_prefix' if i==0 else 'target_planned']
    jobs.append(dict(name=m['arm'],gpu=['1','0'][i%2],module='opex.eval_controlled_adapter',args=args))
name='R22_SELECTED_INTERFACE_READOUT_20261208'
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,models=models,
          selection_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),purpose='Only CALIB-selected new checkpoints, all seeds per chosen cell; reuse R20 otherwise')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
