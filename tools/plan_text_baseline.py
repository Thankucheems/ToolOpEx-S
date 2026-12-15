import json
from remote_control import ROOT,REMOTE,OLD,MODEL

fresh=json.loads((ROOT/'data/FRESH_DEMAND_V1/REMOTE_RECEIPT.json').read_text())['path']+'/DEV_FRESH.jsonl'
schema=json.loads((ROOT/'data/SCHEMA_TRANSFER_V1/REMOTE_RECEIPT.json').read_text())['path']+'/DEV_SCHEMA_TRANSFER.jsonl'
panels=[('fresh',fresh,REMOTE+'/runs/R27_FRESH_DEMAND_20261208/pair_semantic_20261208/PREDICTIONS.jsonl','target','shared'),
        ('native',OLD+'/runs/CYCLE3_DATA_V1/DEV.jsonl',REMOTE+'/runs/R24_NATIVE_MATCHED_20261208/legacy_replay/FIELDS.jsonl','fields','shared'),
        ('schema',schema,REMOTE+'/runs/R23_SCHEMA_TRANSFER_20261208/pair_semantic_20261208/PREDICTIONS.jsonl','target','shared'),
        ('composition',REMOTE+'/datasets/composition_v1_2627d4561f4b/DEV_COMPOSITION.jsonl',REMOTE+'/runs/R20_INTERFACE_READOUT_20261208/target_single_semantic_20261208/local_composition/FIELDS.jsonl','fields','target_shared'),
        ('binding',REMOTE+'/datasets/binding_v1_c750e5bb0f3e/DEV_BINDING.jsonl',REMOTE+'/runs/R20_INTERFACE_READOUT_20261208/target_single_semantic_20261208/local_binding/FIELDS.jsonl','fields','target_shared')]
jobs=[]
for i,(kind,data,reference,form,mode) in enumerate(panels):
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
          '--kind',kind,'--data',data,'--replay-file',reference,'--replay-format',form,'--replay-mode',mode]
    if kind=='native':args+=['--panel',REMOTE+'/runs/R2_PANEL64_FOURSEED_20261207/S20270211_shared/PANEL.json',
                            '--reference',REMOTE+'/runs/R13_NATIVE_TRANSFER_20261208/native/PREDICTIONS.jsonl']
    jobs.append(dict(name=kind,gpu=['1','0'][i%2],module='opex.text_baseline',args=args))
name='R28_TEXT_BASELINE_20261208';plan=dict(root=REMOTE,run_id=name,gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
    purpose='Two predeclared textual instructions, with and without shared target prefix; no expert residual or training; five fixed panels; eight original shared-field replays per panel')
path=ROOT/'output/R0_ENVIRONMENT'/(name+'_PLAN.json');assert not path.exists();path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(name)
