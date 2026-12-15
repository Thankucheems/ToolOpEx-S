"""Evaluate every frozen seed, no adaptive candidate selection."""
import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

source=ROOT/'output/R16_TYPE_REPLICATION_20261208/FROZEN_MODELS.json'
models=json.loads(source.read_text())['models'];assert len(models)==9
jobs=[]
for m in models:
    args=['--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
          '--experts',m['path'],'--data',REMOTE+'/datasets/controlled_ops_v1_0ff9a2a112d2',
          '--local-composition-data',REMOTE+'/datasets/composition_v1_2627d4561f4b/DEV_COMPOSITION.jsonl',
          '--local-binding-data',REMOTE+'/datasets/binding_v1_c750e5bb0f3e/DEV_BINDING.jsonl']
    jobs.append(dict(name=m['group']+'_'+str(m['seed']),gpu=['1','0'][len(jobs)%2],module='opex.eval_controlled_adapter',args=args))
plan=dict(root=REMOTE,run_id='R17_REPLICATION_READOUT_20261208',gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
          models=models,inventory_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
          purpose='All seeds single-field and target-local composition/binding; semantic also schema-type routing; no TEST')
path=ROOT/'output/R0_ENVIRONMENT/R17_REPLICATION_READOUT_20261208_PLAN.json';assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(plan['run_id'])
