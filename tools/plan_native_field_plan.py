import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selected=json.loads((ROOT/'output/R11_CALIB_LR_20261208/SELECTION.json').read_text())['groups']['shared']['selected']
args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
      '--experts',REMOTE+'/runs/'+selected['parent']+'/'+selected['arm']+'/checkpoint_432.pt',
      '--data',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl',
      '--panel',REMOTE+'/runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared/PANEL.json',
      '--reference',REMOTE+'/runs/R13_NATIVE_TRANSFER_20261208/native/PREDICTIONS.jsonl']
plan=dict(root=REMOTE,run_id='R18_NATIVE_FIELD_PLAN_20261208',gpus=['1'],minimum_free_mib=16000,
          jobs=[dict(name='native',gpu='1',module='opex.native_field_plan',args=args)],expert_sha256=selected['checkpoint_sha256'],
          purpose='Fixed predicted key plan versus explicit oracle-key diagnostic, strict local values; no TEST')
path=ROOT/'output/R0_ENVIRONMENT/R18_NATIVE_FIELD_PLAN_20261208_PLAN.json';assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(plan['run_id'])
