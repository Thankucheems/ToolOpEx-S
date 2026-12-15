import json
from remote_control import ROOT,REMOTE,OLD,MODEL

data=json.loads((ROOT/'data/DEMAND_SCOPE_V1R1/REMOTE_RECEIPT.json').read_text())
schema=json.loads((ROOT/'data/SCHEMA_TRANSFER_V1/REMOTE_RECEIPT.json').read_text())
name='R25_DEMAND_ROUTER_20261208'
args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
      '--data',data['path'],'--schema-data',schema['path']+'/DEV_SCHEMA_TRANSFER.jsonl',
      '--composition-data',REMOTE+'/datasets/composition_v1_2627d4561f4b/DEV_COMPOSITION.jsonl',
      '--binding-data',REMOTE+'/datasets/binding_v1_c750e5bb0f3e/DEV_BINDING.jsonl',
      '--native-data',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl',
      '--panel',REMOTE+'/runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared/PANEL.json',
      '--reference',REMOTE+'/runs/R13_NATIVE_TRANSFER_20261208/native/PREDICTIONS.jsonl']
plan=dict(root=REMOTE,run_id=name,gpus=['1'],minimum_free_mib=16000,
          jobs=[dict(name='routing',gpu='1',module='opex.demand_router',args=args)],data=data,
          purpose='Input-only demand classification; TRAIN/CALIB fit, three seeds, bag/contextual; frozen cached execution replay, no TEST')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
