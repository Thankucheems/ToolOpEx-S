"""Freeze all nine training replicates, without selecting by CALIB or DEV."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R16_TYPE_REPLICATION_20261208';root=ROOT/'output'/NAME
REMOTE='/user_home/<SERVER_USER>/Project/PaperMaker/ToolOpEx_Codex_20261207'
models=[];orders={};gains={};lines=['# 三分组训练顺序复现：训练核验','','固定final432，保留全部种子；CALIB仅监测。',
                                  '','|种子|组|训练参数|CALIB正确/144|训练CE末108步均值|','|---|---|---:|---:|---:|']
for seed in (20261208,20261209,20261210):
    for group in ('semantic','shared','type'):
        parent,arm=('R8_CONSTANT_20261208',group) if seed==20261208 and group!='type' else (NAME,group+'_'+str(seed))
        folder=ROOT/'output'/parent/'recovered'/parent/arm
        readout=json.loads((folder/'READOUT.json').read_text());loaded=json.loads((folder/'LOADED.json').read_text())
        updates=[json.loads(x) for x in (folder/'UPDATES.jsonl').read_text().splitlines()]
        assert readout['steps']==len(updates)==432 and updates[-1]['step']==432
        assert loaded['args']['seed']==seed and loaded['args']['lr']==3e-5 and loaded['args']['grouping']==group
        assert loaded['base_sha256']=='988f79e09cca9425e663ba686bc028b74fef21df834a84b3abbb1de93dc868ae'
        assert loaded['trainable_parameters']=={'semantic':9216,'shared':3072,'type':6144}[group]
        if parent==NAME:assert readout['dev_evaluated'] is False and readout['final']=={} and readout['baseline']=={}
        order=hashlib.sha256((folder/'ORDER.json').read_bytes()).hexdigest()
        assert orders.setdefault(seed,order)==order
        gain=json.loads((folder/'CONSTANT_GAINS.json').read_text())
        assert gains.setdefault(group,gain)==gain
        if group=='type':assert gain['counts']==[0,1152,576] and gain['gains'][0]==1
        score=readout['validation'][-1];assert score['step']==432
        correct=score['scores']['planned']['raw_typed_exact'];loss=sum(r['loss'] for r in updates[-108:])/108
        model=dict(seed=seed,group=group,parent=parent,arm=arm,path=REMOTE+'/runs/'+parent+'/'+arm+'/checkpoint_432.pt',
                   sha256=readout['checkpoint_sha256']['checkpoint_432.pt'],calib_correct=correct,order_sha256=order,
                   base_sha256=loaded['base_sha256'],trainable_parameters=loaded['trainable_parameters'],last_quarter_ce=loss)
        models.append(model);lines.append(f'|{seed}|{group}|{loaded["trainable_parameters"]}|{correct}|{loss:.5f}|')
assert len(set(orders.values()))==3
path=root/'FROZEN_MODELS.json';assert not path.exists(),'Do not overwrite the frozen all-seed inventory'
path.write_text(json.dumps(dict(policy='All seeds, fixed final432; no selection',models=models),indent=2),encoding='utf-8')
(root/'TRAINING_READOUT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines))
