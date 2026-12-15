"""Frozen local-interface routing comparison, including the schema-type shortcut."""
import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selection_path=ROOT/'output/R11_CALIB_LR_20261208/SELECTION.json'
selection=json.loads(selection_path.read_text());chosen=selection['groups']['semantic']['selected']
sources=json.loads((ROOT/'output/R0_ENVIRONMENT/R10_FIELD_LOCAL_20261208_PLAN.json').read_text())['jobs']
jobs=[]
for source in sources:
    dataset=source['name'];data=source['args'][-1]
    ref='R7_ROUTING_20261208/routing' if dataset=='composition' else 'R9_BINDING_20261208/binding'
    jobs.append(dict(name=dataset,gpu=['1','0'][len(jobs)%2],module='opex.local_routing',args=[
        '--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
        '--experts',REMOTE+'/runs/'+chosen['parent']+'/'+chosen['arm']+'/checkpoint_432.pt',
        '--routers',REMOTE+'/runs/R7_ROUTING_20261208/routing','--data',data,
        '--reference',REMOTE+'/runs/R12_LOCAL_CONTROLS_V2_20261208/semantic_'+dataset+'/PREDICTIONS.jsonl',
        '--routing-reference',REMOTE+'/runs/'+ref+'/PREDICTIONS.jsonl']))
plan=dict(root=REMOTE,run_id='R14_LOCAL_ROUTING_20261208',gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
          purpose='Frozen one-target-prefix constant experts with input-predicted and schema-type routes',
          selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),expert_sha256=chosen['checkpoint_sha256'])
path=ROOT/'output/R0_ENVIRONMENT/R14_LOCAL_ROUTING_20261208_PLAN.json';assert not path.exists()
path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(plan['run_id'])
