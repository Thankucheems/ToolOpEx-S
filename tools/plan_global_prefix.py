"""One shared checkpoint; global-versus-repeated prefix controls on three panels."""
import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selection_path=ROOT/'output/R11_CALIB_LR_20261208/SELECTION.json'
selected=json.loads(selection_path.read_text())['groups']['shared']['selected']
sources=[('native',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl',REMOTE+'/runs/R13_NATIVE_TRANSFER_20261208/native/PREDICTIONS.jsonl'),
         ('composition',REMOTE+'/datasets/composition_v1_2627d4561f4b/DEV_COMPOSITION.jsonl',REMOTE+'/runs/R8_CONSTANT_20261208/shared/composition/PREDICTIONS.jsonl'),
         ('binding',REMOTE+'/datasets/binding_v1_c750e5bb0f3e/DEV_BINDING.jsonl',REMOTE+'/runs/R9_BINDING_20261208/binding/PREDICTIONS.jsonl')]
jobs=[]
for kind,data,reference in sources:
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
          '--experts',REMOTE+'/runs/'+selected['parent']+'/'+selected['arm']+'/checkpoint_432.pt',
          '--data',data,'--reference',reference,'--kind',kind]
    if kind=='native':args+=['--panel',REMOTE+'/runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared/PANEL.json']
    jobs.append(dict(name=kind,gpu=['1','0'][len(jobs)%2],module='opex.global_prefix',args=args))
plan=dict(root=REMOTE,run_id='R15_GLOBAL_PREFIX_20261208',gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
          selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),expert_sha256=selected['checkpoint_sha256'],
          purpose='Single pooled shared prompt versus repeated field prompts, no oracle routing or field plan')
path=ROOT/'output/R0_ENVIRONMENT/R15_GLOBAL_PREFIX_20261208_PLAN.json';assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(plan['run_id'])
