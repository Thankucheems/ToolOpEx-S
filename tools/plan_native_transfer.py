"""Freeze the selected unconditional shared adapter on the old native DEV panel."""
import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selection_path=ROOT/'output/R11_CALIB_LR_20261208/SELECTION.json'
selection=json.loads(selection_path.read_text());chosen=selection['groups']['shared']['selected']
job=dict(name='native',gpu='1',module='opex.native_transfer',args=[
    '--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
    '--experts',REMOTE+'/runs/'+chosen['parent']+'/'+chosen['arm']+'/checkpoint_432.pt',
    '--data',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl',
    '--reference',REMOTE+'/runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared'])
plan=dict(root=REMOTE,run_id='R13_NATIVE_TRANSFER_20261208',gpus=['1'],minimum_free_mib=16000,jobs=[job],
          purpose='No-oracle shared constant transfer, fixed structural scales and copy/no-copy controls on existing native DEV panel',
          selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),expert_sha256=chosen['checkpoint_sha256'])
path=ROOT/'output/R0_ENVIRONMENT/R13_NATIVE_TRANSFER_20261208_PLAN.json';assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(plan['run_id'])
