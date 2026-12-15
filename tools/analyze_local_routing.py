"""Local predicted routing versus oracle and equally scoped trained shared prompts."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R14_LOCAL_ROUTING_20261208';root=ROOT/'output'/NAME
report={};lines=['# 局部接口预测路由读出','','Oracle逐字段全文与R12重放；两分类头预测与R7/R9一致。type_rule仅用schema类型，无复制bank。',
                '','|面板|路线|路由字段正确/288|JSON正确/144|结构可组装/144|相对已训练共享修复/损害|',
                '|---|---|---:|---:|---:|---:|']
for dataset in ('composition','binding'):
    folder=root/'recovered'/NAME/dataset
    rows=[json.loads(x) for x in (folder/'PREDICTIONS.jsonl').read_text(encoding='utf-8').splitlines()]
    bykey={(r['query_id'],r['route']):r for r in rows};assert len(rows)==len(bykey)==144*4
    readout=json.loads((folder/'READOUT.json').read_text());assert readout['oracle_field_text_replays']==288
    routing=json.loads((folder/'ROUTING.json').read_text())
    source=ROOT/'output/R12_LOCAL_CONTROLS_V2_20261208/recovered/R12_LOCAL_CONTROLS_V2_20261208'/('shared_'+dataset)/'PREDICTIONS.jsonl'
    shared={r['query_id']:r for r in map(json.loads,source.read_text(encoding='utf-8').splitlines()) if r['mode']=='target_planned'}
    summary={'routing':routing,'routes':{}}
    for route in ('oracle','bag','contextual','type_rule'):
        counts=Counter();paired={b:{'fixes':[],'harms':[]} for b in ('oracle','trained_shared')}
        for row in rows:
            if row['route']!=route:continue
            q=row['query_id'];ok=row['result']['raw_typed_exact'];oracle=bykey[q,'oracle']
            counts.update(n=1,correct=ok,valid=row['result']['valid'],route_fields_correct=sum(a==b for a,b in zip(row['assignments'],oracle['assignments'])),
                          route_all_correct=row['assignments']==oracle['assignments'],**row['field_counts'])
            for baseline,old in (('oracle',oracle),('trained_shared',shared[q])):
                prior=old['result']['raw_typed_exact']
                if ok and not prior:paired[baseline]['fixes'].append(q)
                if prior and not ok:paired[baseline]['harms'].append(q)
        assert counts['n']==144 and counts['route_fields_correct']==routing['classification'][route]['correct']
        summary['routes'][route]=dict(counts=dict(counts),paired=paired)
        p=paired['trained_shared']
        lines.append(f"|{dataset}|{route}|{counts['route_fields_correct']}|{counts['correct']}|{counts['valid']}|{len(p['fixes'])}/{len(p['harms'])}|")
    report[dataset]=summary
lines+=['','类别命中与最终效用分别报告。type_rule只适用于该语料的number/string类型相关性；接近Oracle不证明操作意图识别成功。',
        'contextual需要额外3B表示前向，bag和类型规则成本较低；提取秒数见ANALYSIS.json。开发面板重复组件，非确认实验。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
