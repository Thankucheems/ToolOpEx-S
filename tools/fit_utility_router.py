"""Fit all nine prespecified utility heads locally from immutable execution labels."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.utility_router import fit_head,THRESHOLDS,policy_counts
from opex.native_field_plan import native_plan_bank

def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

root=ROOT/'output/R31_UTILITY_ROUTER_20261208';out=root/'heads';out.mkdir(exist_ok=False);started=time.monotonic()
cache=root/'features';receipts=jr(cache/'RECEIPTS.json')
for r in receipts:assert sha(cache/r['file'])==r['sha256']
features=torch.load(cache/'R26_FEATURES.pt',map_location='cpu',weights_only=True)
features['FRESH']=torch.load(cache/'R27_FRESH_FEATURES.pt',map_location='cpu',weights_only=True)
labels_path=ROOT/'output/R30_UTILITY_LABELS_20261208/UTILITY.jsonl';labels=read(labels_path)
audit=jr(labels_path.parent/'AUDIT.json');assert not audit['pilot']
loaded=jr(ROOT/'output/R26_SCHEMA_DEMAND_20261208/recovered/R26_SCHEMA_DEMAND_20261208/routing/LOADED.json')
for s in ('TRAIN','CALIB'):assert loaded['manifest']['sha256'][s+'.jsonl']==audit['arms']['shared']['loaded']['data_sha256'][s]
torch.set_num_threads(1);torch.manual_seed(20261208)
config=dict(seeds=[20261208,20261209,20261210],experts=['semantic_'+str(s) for s in (20261208,20261209,20261210)],
    thresholds=THRESHOLDS,epochs=100,lr=1e-3,weight_decay=0.01,batch=64,labels_sha256=sha(labels_path),
    features=receipts,device='cpu',pid=os.getpid(),python=platform.python_version(),torch=torch.__version__,
    selection='max CALIB exact correct; fewer harms; fewer active; earlier epoch; higher threshold',
    class_order=['harm','tie','fix'],feature_contract='unchanged R26 feature_raw, frozen contextual state',
    fit_splits=['TRAIN','CALIB'],base_sha256=loaded['base_sha256'])
write(root/'PLAN.json',config);reports=[]
for expert in config['experts']:
    lut={(r['split'],r['query_id'],r['field']):r for r in labels if r['expert']==expert}
    assert len(lut)==3168
    aligned={}
    for split in ('TRAIN','CALIB'):
        meta=features[split]['metadata'];rows=[lut[split,m['query_id'],m['field']] for m in meta]
        assert len(rows)==(2880 if split=='TRAIN' else 288)
        assert {(s,q,f) for s,q,f in lut if s==split}=={(split,m['query_id'],m['field']) for m in meta}
        aligned[split]=dict(y=torch.tensor([r['gain']+1 for r in rows],dtype=torch.long),
            base=torch.tensor([r['shared_correct'] for r in rows],dtype=torch.bool),
            adapted=torch.tensor([r['adapted_correct'] for r in rows],dtype=torch.bool))
    for seed in config['seeds']:
        name=expert+'_head_'+str(seed);folder=out/name;folder.mkdir()
        head,choice,history=fit_head(features['TRAIN']['contextual'],aligned['TRAIN']['y'],features['CALIB']['contextual'],
            aligned['CALIB']['base'],aligned['CALIB']['adapted'],seed)
        checkpoint=dict(head=head.state_dict(),threshold=choice['threshold'],expert=expert,seed=seed,
            expert_sha256=audit['arms'][expert]['loaded']['experts_sha256'],base_sha256=loaded['base_sha256'],
            selected_epoch=choice['epoch'],class_order=config['class_order'],kind='contextual_utility')
        torch.save(checkpoint,folder/'HEAD.pt');counts={}
        with (folder/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f,torch.no_grad():
            for split,data in features.items():
                prob=head(data['contextual']).softmax(-1);utilities=prob[:,2]-prob[:,0]
                compatible=torch.tensor([native_plan_bank({'type':m['type']},'semantic',True)>=0 for m in data['metadata']],dtype=torch.bool)
                enabled=(utilities>choice['threshold']) & compatible
                if split in aligned:
                    counts[split]=policy_counts(enabled,aligned[split]['base'],aligned[split]['adapted'])
                    counts[split]['class_correct']=int((prob.argmax(-1)==aligned[split]['y']).sum())
                else:counts[split]=dict(n=len(enabled),activated=int(enabled.sum()))
                for m,u,en,ps in zip(data['metadata'],utilities.tolist(),enabled.tolist(),prob.tolist()):
                    f.write(json.dumps(dict(split=split,query_id=m['query_id'],field=m['field'],type=m['type'],
                        enabled=en,expected_utility=u,probabilities=ps),ensure_ascii=False)+'\n')
        assert counts['CALIB']==dict(choice['counts'],class_correct=counts['CALIB']['class_correct'])
        report=dict(name=name,expert=expert,seed=seed,choice=choice,counts=counts,parameters=sum(p.numel() for p in head.parameters()),
            checkpoint_sha256=sha(folder/'HEAD.pt'),predictions_sha256=sha(folder/'PREDICTIONS.jsonl'))
        write(folder/'HISTORY.json',history);write(folder/'READOUT.json',report);reports.append(report)
write(root/'FIT_READOUT.json',dict(heads=reports,seconds=time.monotonic()-started))
print(json.dumps([dict(name=r['name'],epoch=r['choice']['epoch'],threshold=r['choice']['threshold'],calib=r['counts']['CALIB']) for r in reports]))
