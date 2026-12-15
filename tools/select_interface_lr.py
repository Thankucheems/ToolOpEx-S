"""Choose one LR per interface/group using all three CALIB seeds; never DEV."""
from collections import defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R21_INTERFACE_LR_20261208';root=ROOT/'output'/NAME
REMOTE='/user_home/<SERVER_USER>/Project/PaperMaker/ToolOpEx_Codex_20261207'
high=json.loads((ROOT/'output/R19_INTERFACE_TRAIN_20261208/FROZEN_MODELS.json').read_text())['models']
pools=defaultdict(lambda:defaultdict(list));all_low=[]
for old in high:
    folder=root/'recovered'/NAME/old['arm'];prior=ROOT/'output'/old['parent']/'recovered'/old['parent']/old['arm']
    loaded=json.loads((folder/'LOADED.json').read_text());readout=json.loads((folder/'READOUT.json').read_text());a=loaded['args']
    assert a['lr']==3e-6 and a['calib_only'] and readout['dev_evaluated'] is False and readout['final']=={} and readout['steps']==432
    assert (a['interface'],a['grouping'],a['seed'])==(old['interface'],old['group'],old['seed'])
    assert loaded['base_sha256']==old['base_sha256']
    for name in ('ORDER.json','CONSTANT_GAINS.json'):assert (folder/name).read_bytes()==(prior/name).read_bytes()
    updates=[json.loads(x) for x in (folder/'UPDATES.jsonl').read_text().splitlines()];assert len(updates)==432
    val=readout['validation'][-1];assert val['step']==432
    low=dict(old,parent=NAME,path=REMOTE+'/runs/'+NAME+'/'+old['arm']+'/checkpoint_432.pt',
             sha256=readout['checkpoint_sha256']['checkpoint_432.pt'],lr=3e-6,calib_correct=val['scores']['planned']['raw_typed_exact'],
             last_quarter_ce=sum(x['loss'] for x in updates[-108:])/108)
    key=old['interface']+'/'+old['group'];pools[key][3e-5].append(dict(old,lr=3e-5));pools[key][3e-6].append(low);all_low.append(low)
selected=[];groups={};lines=['# 接口学习率：三种子CALIB选择','','一个接口/分组的三种子共用所选学习率，不选最佳种子。',
                           '','|接口/分组|3e-5 CALIB三种子|3e-6 CALIB三种子|所选LR|','|---|---|---|---:|']
for key,candidates in pools.items():
    assert all({m['seed'] for m in rr}=={20261208,20261209,20261210} for rr in candidates.values())
    scores={lr:sum(m['calib_correct'] for m in rr) for lr,rr in candidates.items()}
    lr=min(scores,key=lambda x:(-scores[x],x));selected.extend(candidates[lr])
    groups[key]=dict(sums=scores,selected_lr=lr,candidates={str(k):v for k,v in candidates.items()})
    values=lambda rate:'/'.join(str(m['calib_correct']) for m in sorted(candidates[rate],key=lambda m:m['seed']))
    lines.append(f'|{key}|{values(3e-5)}|{values(3e-6)}|{lr}|')
assert len(selected)==18
path=root/'SELECTION.json';assert not path.exists(),'Do not overwrite a frozen CALIB selection'
path.write_text(json.dumps(dict(policy='Maximum summed final CALIB across all three seeds; ties lower LR; no DEV',groups=groups,models=selected),indent=2),encoding='utf-8')
(root/'CALIB_READOUT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines))
