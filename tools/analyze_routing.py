"""Input-only routing readout with oracle replay and paired execution audits."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NAME='R7_ROUTING_20261208';root=ROOT/'output'/NAME
loc=root/'recovered'/NAME/'routing'


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]


rows={(r['split'],r['query_id'],r['route']):r for r in read(loc/'PREDICTIONS.jsonl')}
assert len(rows)==2*144*3
refs={
    'DEV':read(ROOT/'output/R4_INPUT_MATCHED_20261208/recovered/R4_INPUT_MATCHED_20261208/evidence/FINAL_DEV.jsonl'),
    'COMPOSITION':read(ROOT/'output/R5_COMPOSITION_20261208/recovered/R5_COMPOSITION_20261208/evidence/PREDICTIONS.jsonl')
}
report={'datasets':{},'classifiers':{}}
for kind in ('bag','contextual'):
    result=json.loads((loc/('CLASSIFICATION_'+kind+'.json')).read_text())
    report['classifiers'][kind]={k:v for k,v in result.items() if k!='history'}
report['feature_cost']=json.loads((loc/'FEATURES.json').read_text())
lines=['# 输入预测路由开发读出','','专家与3B冻结；两种9219参数线性路由头由TRAIN训练、CALIB选epoch。',
       '','|面板|路由|路由字段正确|全部字段路由正确题数|JSON正确|相对Oracle修复/损害|',
       '|---|---|---:|---:|---:|---:|']
for split,ref in refs.items():
    ids={q for sp,q,route in rows if sp==split};assert len(ids)==144
    ref={r['query_id']:r for r in ref if r['mode']=='planned'}
    assert all(rows[split,q,'oracle']['stream']['text']==ref[q]['stream']['text'] for q in ids),('Oracle replay mismatch',split)
    summary={}
    for kind in ('oracle','bag','contextual'):
        c=Counter();cases={'fixes':[],'harms':[],'routing_errors':[],'wrong_route_still_correct':[]}
        for q in sorted(ids):
            row=rows[split,q,kind];oracle=rows[split,q,'oracle']
            ok=row['result']['raw_typed_exact'];oldok=oracle['result']['raw_typed_exact']
            assert len(row['assignments'])==len(oracle['assignments'])
            fieldcorrect=sum(a==b for a,b in zip(row['assignments'],oracle['assignments']))
            matched=row['assignments']==oracle['assignments']
            c.update(n=1,correct=ok,valid=row['result']['valid'],correct_fields=len(row['result']['correct_fields']),
                     route_fields_correct=fieldcorrect,route_fields_n=len(oracle['assignments']),route_all_correct=matched)
            if matched:assert row['stream']['text']==oracle['stream']['text']
            else:
                cases['routing_errors'].append(q)
                if ok:cases['wrong_route_still_correct'].append(q)
            if ok and not oldok:cases['fixes'].append(q)
            if oldok and not ok:cases['harms'].append(q)
        if kind!='oracle':assert c['route_fields_correct']==report['classifiers'][kind]['scores'][split]['correct']
        summary[kind]=dict(counts=dict(c),cases=cases)
        lines.append(f"|{split}|{kind}|{c['route_fields_correct']}/{c['route_fields_n']}|{c['route_all_correct']}/144|{c['correct']}/144|{len(cases['fixes'])}/{len(cases['harms'])}|")
    report['datasets'][split]=summary
lines+=['','Oracle完整输出已与R4/R5逐字重放校验。分类混淆矩阵、包含三类的macro-F1、配对query_id和表示提取时间见ANALYSIS.json。',
        '上下文化路由每个字段需要额外3B前向，不能与bag表示声称同算量；分类正确不等于最终JSON正确。',
        '这仅是六原语的三组预测路由，不能外推为旧六类taxonomy或字段存在性已解决。组合面板重复组件，仍为探索性开发读出。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
