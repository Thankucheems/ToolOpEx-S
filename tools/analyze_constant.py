"""Constant versus dense banks, with initialization/order/frozen control checks."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R8_CONSTANT_20261208'
root=ROOT/'output'/NAME;report={}


def read(path):
    return {(r['query_id'],r['mode']):r for r in map(json.loads,path.read_text(encoding='utf-8').splitlines())}


lines=['# 从零训练常量提示对照','','固定432步；常量增益由TRAIN特征L1均值确定，近似首步尺度匹配，并非全程优化等价。',
       '','|分组|常量参数|单字段常量/dense|组合常量/dense|组合相对dense修复/损害|',
       '|---|---:|---:|---:|---:|']
for arm in ('semantic','shared','shuffled'):
    folder=root/'recovered'/NAME/arm
    refname='R4_INPUT_MATCHED_20261208' if arm=='semantic' else 'R4_GROUPING_20261208'
    refarm='evidence' if arm=='semantic' else arm
    ref=ROOT/'output'/refname/'recovered'/refname/refarm
    baseline=read(folder/'BASELINE_DEV.jsonl');oldbase=read(ref/'BASELINE_DEV.jsonl')
    assert baseline.keys()==oldbase.keys()
    assert all(r['stream']['text']==oldbase[k]['stream']['text'] for k,r in baseline.items())
    assert json.loads((folder/'ORDER.json').read_text())==json.loads((ref/'ORDER.json').read_text())
    loaded=json.loads((folder/'LOADED.json').read_text())
    assert loaded['trainable_parameters']==(3072 if arm=='shared' else 9216)
    result={'parameters':loaded['trainable_parameters'],'gains':json.loads((folder/'CONSTANT_GAINS.json').read_text()),'datasets':{}}
    for dataset,path,oldpath in (
        ('single',folder/'FINAL_DEV.jsonl',ref/'FINAL_DEV.jsonl'),
        ('composition',folder/'composition/PREDICTIONS.jsonl',ROOT/'output/R5_COMPOSITION_20261208/recovered/R5_COMPOSITION_20261208'/refarm/'PREDICTIONS.jsonl')
    ):
        rows=read(path);old=read(oldpath);counts=Counter();cases={'fixes':[],'harms':[]}
        for key,row in rows.items():
            q,mode=key
            if mode in ('shared','no_prefix'):
                assert row['stream']['text']==old[key]['stream']['text'],('Frozen control drift',arm,dataset,key)
            if mode!='planned':continue
            ok=row['result']['raw_typed_exact'];prior=old[key]['result']['raw_typed_exact']
            counts.update(n=1,constant=ok,dense=prior,valid=row['result']['valid'],correct_fields=len(row['result']['correct_fields']))
            if ok and not prior:cases['fixes'].append(q)
            if prior and not ok:cases['harms'].append(q)
        assert counts['n']==144
        result['datasets'][dataset]=dict(counts=dict(counts),cases=cases)
    updates=[json.loads(x) for x in (folder/'UPDATES.jsonl').read_text().splitlines()]
    result['optimization']=dict(steps=len(updates),first=updates[0],last=updates[-1],
          quarter_mean_ce=[sum(x['loss'] for x in updates[i:i+108])/len(updates[i:i+108]) for i in range(0,len(updates),108)])
    report[arm]=result
    a=result['datasets']['single']['counts'];b=result['datasets']['composition']['counts'];c=result['datasets']['composition']['cases']
    lines.append(f"|{arm}|{result['parameters']}|{a['constant']}/{a['dense']}|{b['constant']}/{b['dense']}|{len(c['fixes'])}/{len(c['harms'])}|")
lines+=['','初始完整输出、训练顺序、single及composition冻结控制均逐字校验。计数均为144题。',
        '共享前缀仍读取请求；低参数残差不是独立运算器。此为一次训练顺序和重复DEV组件上的开发结果。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
