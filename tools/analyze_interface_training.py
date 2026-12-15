"""Audit and freeze all interface-training checkpoints, without model selection."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R19_INTERFACE_TRAIN_20261208';root=ROOT/'output'/NAME
REMOTE='/user_home/<SERVER_USER>/Project/PaperMaker/ToolOpEx_Codex_20261207'
plan=json.loads((root/'PLAN.json').read_text());models=[];gains={}
prior=json.loads((ROOT/'output/R16_TYPE_REPLICATION_20261208/FROZEN_MODELS.json').read_text())['models']
orders={m['seed']:m['order_sha256'] for m in prior}
lines=['# 匹配接口训练核验','','固定final432，全部18模型保留，CALIB仅监测。','','|接口|种子|分组|CALIB正确/144|末108步CE|','|---|---|---|---:|---:|']
for job in plan['jobs']:
    folder=root/'recovered'/NAME/job['name'];loaded=json.loads((folder/'LOADED.json').read_text());args=loaded['args']
    seed,group,interface=args['seed'],args['grouping'],args['interface']
    r=json.loads((folder/'READOUT.json').read_text());updates=[json.loads(x) for x in (folder/'UPDATES.jsonl').read_text().splitlines()]
    assert r['steps']==len(updates)==432 and r['dev_evaluated'] is False and r['final']=={}
    assert args['lr']==3e-5 and args['calib_only'] and loaded['trainable_parameters']=={'semantic':9216,'shared':3072,'type':6144}[group]
    assert loaded['base_sha256']==prior[0]['base_sha256']
    assert hashlib.sha256((folder/'ORDER.json').read_bytes()).hexdigest()==orders[seed]
    gain=json.loads((folder/'CONSTANT_GAINS.json').read_text());assert gains.setdefault((interface,group),gain)==gain
    assert gain['counts']=={'semantic':[288,864,576],'shared':[1728,0,0],'type':[0,1152,576]}[group]
    if interface=='target_single':
        old=next(m for m in prior if m['seed']==seed and m['group']==group)
        path=ROOT/'output'/old['parent']/'recovered'/old['parent']/old['arm']/'CONSTANT_GAINS.json'
        assert gain==json.loads(path.read_text())
    else:assert loaded['paired_manifest']['version']=='controlled_local_train_v1'
    score=r['validation'][-1];assert score['step']==432
    correct=score['scores']['planned']['raw_typed_exact'];loss=sum(x['loss'] for x in updates[-108:])/108
    models.append(dict(seed=seed,group=group,interface=interface,parent=NAME,arm=job['name'],path=REMOTE+'/runs/'+NAME+'/'+job['name']+'/checkpoint_432.pt',
                       sha256=r['checkpoint_sha256']['checkpoint_432.pt'],base_sha256=loaded['base_sha256'],calib_correct=correct,last_quarter_ce=loss))
    lines.append(f'|{interface}|{seed}|{group}|{correct}|{loss:.5f}|')
assert len(models)==18
path=root/'FROZEN_MODELS.json';assert not path.exists()
path.write_text(json.dumps(dict(policy='All 18 models; final432; no selection',models=models),indent=2),encoding='utf-8')
(root/'TRAINING_READOUT_ZH.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines))
