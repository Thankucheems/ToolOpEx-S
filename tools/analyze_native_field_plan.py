from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R18_NATIVE_FIELD_PLAN_20261208';root=ROOT/'output'/NAME
folder=root/'recovered'/NAME/'native'
rows=[json.loads(x) for x in (folder/'PREDICTIONS.jsonl').read_text(encoding='utf-8').splitlines()]
bykey={(r['query_id'],r['plan'],r['mode']):r for r in rows};assert len(bykey)==len(rows)==64*6
plan=json.loads((root/'PLAN.json').read_text());loaded=json.loads((folder/'LOADED.json').read_text())
assert loaded['experts_sha256']==plan['expert_sha256']
readout=json.loads((folder/'READOUT.json').read_text());assert readout['plan_counts']['correct_predicted_keys']==57
report={};lines=['# 原生字段计划与值生成诊断','','预测字段计划来自冻结基线；Oracle仅提供金标键，不能作为部署成绩。相同字段在两计划复用同一次生成。',
                  '','|计划|值模式|raw严格/64|数值语义/64|P1语义/64|可组装/64|截断字段|相对同计划共享修复/损害|',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
for p in ('predicted','oracle'):
    for mode in ('no_prefix','shared','adapted'):
        counts=Counter();pairs={'fixes':[],'harms':[]}
        for r in rows:
            if (r['plan'],r['mode'])!=(p,mode):continue
            q=r['query_id'];s=r['result'];old=bykey[q,p,'shared']['result']['raw_typed_exact']
            counts.update(n=1,raw=s['raw_typed_exact'],semantic=s['raw_semantic'],p1_semantic=s['p1_semantic'],valid=s['valid'],caps=r['caps'])
            other=bykey[q,'oracle' if p=='predicted' else 'predicted',mode]
            for field in r['field_outputs'].keys()&other['field_outputs'].keys():assert r['field_outputs'][field]==other['field_outputs'][field]
            if s['raw_typed_exact'] and not old:pairs['fixes'].append(q)
            if old and not s['raw_typed_exact']:pairs['harms'].append(q)
        assert counts['n']==64
        if p=='predicted':assert counts['raw']<=57
        report[p+'/'+mode]=dict(counts=dict(counts),paired_vs_shared=pairs)
        lines.append('|'+p+'|'+mode+'|'+'|'.join(str(counts[k]) for k in ('raw','semantic','p1_semantic','valid','caps'))+f'|{len(pairs["fixes"])}/{len(pairs["harms"])}|')
lines+=['','原联合共享54/64；固定预测键集合正确57/64是该计划严格正确率上限，局部生成不能修复缺失或多余键。',
        'Oracle计划与多次字段生成均增加条件/成本，不能将其与联合54直接宣称公平部署提升。默认政策和自由文本标签歧义仍需定点说明。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(results=report,readout=readout),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
