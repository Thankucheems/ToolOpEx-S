"""Evaluate the frozen CALIB selection; retain original fixed-LR results."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];root=ROOT/'output/R11_CALIB_LR_20261208'
selection=json.loads((root/'SELECTION.json').read_text());report={'selection':selection,'groups':{}}


def read(path):
    return {(r['query_id'],r['mode']):r for r in map(json.loads,path.read_text(encoding='utf-8').splitlines())}


lines=['# CALIB所选常量提示开发读出','','只以固定432步CALIB成绩选择；原固定3e-5结果保留。这是已观察DEV后的探索性优化检查。',
       '','|分组|所选lr|CALIB/144|single所选/原R8|composition所选/原R8|',
       '|---|---:|---:|---:|---:|']
for group,choice in selection['groups'].items():
    old=ROOT/'output/R8_CONSTANT_20261208/recovered/R8_CONSTANT_20261208'/group
    chosen=choice['selected'];reuse=choice['reuse_existing_dev']
    folder=old if reuse else ROOT/'output/R11_SELECTED_20261208/recovered/R11_SELECTED_20261208'/group
    if not reuse:assert json.loads((folder/'LOADED.json').read_text())['experts_sha256']==chosen['checkpoint_sha256']
    summary={'reused':reuse,'datasets':{}}
    for dataset,name in (('single','FINAL_DEV.jsonl'),('composition','composition/PREDICTIONS.jsonl')):
        rows=read(folder/name);prior=read(old/name);counts=Counter();cases={'fixes':[],'harms':[]};ops=Counter()
        for k,row in rows.items():
            q,mode=k
            if mode in ('shared','no_prefix'):assert row['stream']['text']==prior[k]['stream']['text']
            if mode!='planned':continue
            a=row['result']['raw_typed_exact'];b=prior[k]['result']['raw_typed_exact']
            counts.update(n=1,selected=a,old=b,valid=row['result']['valid'],correct_fields=len(row['result']['correct_fields']))
            if a and not b:cases['fixes'].append(q)
            if b and not a:cases['harms'].append(q)
            if row.get('operation'):ops[row['operation']]+=a
        assert counts['n']==144
        summary['datasets'][dataset]=dict(counts=dict(counts),cases=cases,per_operation_correct=dict(ops))
    report['groups'][group]=summary
    a=summary['datasets']['single']['counts'];b=summary['datasets']['composition']['counts']
    lines.append(f"|{group}|{chosen['lr']}|{chosen['calib_correct']}|{a['selected']}/{a['old']}|{b['selected']}/{b['old']}|")
lines+=['','所选新工件的权重摘要与冻结选择一致；shared/no_prefix控制与原R8完整输出一致。',
        '旧工件胜出时复用原预测，见SELECTION.json，不算独立重复。组合组件重复，无iid显著性声明。','']
(root/'SELECTED_ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
