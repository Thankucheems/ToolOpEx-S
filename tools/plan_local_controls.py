"""Prepare post-selection local-interface controls, without examining DEV outcomes."""
import hashlib
import json
from remote_control import ROOT,REMOTE,OLD,MODEL

selection_path=ROOT/'output/R11_CALIB_LR_20261208/SELECTION.json'
selection=json.loads(selection_path.read_text())
original=json.loads((ROOT/'output/R0_ENVIRONMENT/R10_FIELD_LOCAL_20261208_PLAN.json').read_text())
sources={j['name']:j['args'][-1] for j in original['jobs']}
jobs=[]
def add(name,experts,data,modes):
    jobs.append(dict(name=name,gpu=['1','0'][len(jobs)%2],module='opex.field_local_probe',args=[
          '--model',MODEL,'--checkpoint',OLD+'/runs/OP13_PYRAMID_V1/S20270211_shared/checkpoint_final.pt',
          '--experts',experts,'--data',data,'--modes',modes]))
for dataset,data in sources.items():
    add('dense_'+dataset,REMOTE+'/runs/R4_INPUT_MATCHED_20261208/evidence/checkpoint_432.pt',data,'other_experts_off')
for group in ('semantic','shared','shuffled'):
    chosen=selection['groups'][group]['selected']
    experts=REMOTE+'/runs/'+chosen['parent']+'/'+chosen['arm']+'/checkpoint_432.pt'
    for dataset,data in sources.items():
        add(group+'_'+dataset,experts,data,'all_planned,target_planned,other_experts_off')
plan=dict(root=REMOTE,run_id='R12_LOCAL_CONTROLS_V2_20261208',gpus=['1','0'],minimum_free_mib=16000,jobs=jobs,
          selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
          purpose='Position-preserving other-expert ablation and CALIB-selected trained constant shared controls')
path=ROOT/'output/R0_ENVIRONMENT/R12_LOCAL_CONTROLS_V2_20261208_PLAN.json'
assert not path.exists(),'Do not overwrite a prepared plan'
path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
print(json.dumps([(j['name'],j['gpu']) for j in jobs]))
