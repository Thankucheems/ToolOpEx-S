import json
from remote_control import ROOT,REMOTE,OLD,MODEL

data=json.loads((ROOT/'data/SCOPE_TRAIN_V1/DEPLOY_RECEIPT.json').read_text())['path']
name='R32_BACKWARD_REPEAT_20261208'
args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
      '--data',data+'/A_TRAIN.jsonl','--order',REMOTE+'/runs/R32_SCOPE_TRAIN_20261208/A_shared_20261208_low/ORDER.json',
      '--gains',REMOTE+'/runs/R32_SCOPE_TRAIN_PILOT_20261208/A_shared_20261208_low/CONSTANT_GAINS.json']
plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,
    jobs=[dict(name='gpu'+gpu,gpu=gpu,module='opex.backward_repeat',args=args) for gpu in ('1','0')],
    purpose='Diagnose nonidentical pilot/full first gradients: unchanged model/data/order; four repeated backward passes on default versus math SDPA on two GPUs; no optimizer step')
p=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not p.exists();p.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
