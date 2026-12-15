"""Paired native transfer readout with raw/default-policy scores kept separate."""
from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R13_NATIVE_TRANSFER_20261208';root=ROOT/'output'/NAME
folder=root/'recovered'/NAME/'native'
rows=[json.loads(x) for x in (folder/'PREDICTIONS.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(rows)==64*8
bykey={(r['query_id'],r['mode']):r for r in rows};assert len(bykey)==len(rows)
plan=json.loads((root/'PLAN.json').read_text());loaded=json.loads((folder/'LOADED.json').read_text())
assert loaded['experts_sha256']==plan['expert_sha256']
assert json.loads((folder/'READOUT.json').read_text())['native_control_text_replays']==128
report={'modes':{},'paired':{}}
lines=['# 原生DEV固定面板迁移','','旧64题覆盖面板；无金标路线、无字段计划、无后置过滤。128个复制混合控制全文与R2重放一致。',
       '','|模式|raw类型严格|raw数值语义|P1类型严格|P1数值语义|合法JSON|正确字段|',
       '|---|---:|---:|---:|---:|---:|---:|']
modes=('no_prefix_lm','shared_lm','adapted_lm','adapted_l2_lm','adapted_l1_lm','no_prefix_copy','shared_copy','adapted_copy')
for mode in modes:
    count=Counter();strata=defaultdict(Counter)
    for row in rows:
        if row['mode']!=mode:continue
        s=row['result'];metrics=dict(n=1,raw=s['raw_typed_exact'],semantic=s['raw_semantic'],p1=s['p1_typed_exact'],
          p1_semantic=s['p1_semantic'],valid=s['valid'],correct_fields=len(s['correct_fields']),missing=len(s['missing']),
          extra=len(s['extra']),caps=not row['stream']['terminated'])
        count.update(metrics)
        bin='one' if row['schema_fields']==1 else 'two_to_four' if row['schema_fields']<=4 else 'five_plus'
        strata[bin].update(metrics)
    report['modes'][mode]=dict(counts=dict(count),by_schema_fields=dict(strata))
    lines.append('|'+mode+'|'+'|'.join(str(count[k]) for k in ('raw','semantic','p1','p1_semantic','valid','correct_fields'))+'|')
for mode in ('adapted_lm','adapted_l2_lm','adapted_l1_lm','adapted_copy'):
    baseline='shared_copy' if mode=='adapted_copy' else 'shared_lm'
    paired={}
    for metric in ('raw_typed_exact','p1_semantic'):
        cases={'fixes':[],'harms':[]}
        for row in rows:
            if row['mode']!=mode:continue
            q=row['query_id'];a=row['result'][metric];b=bykey[q,baseline]['result'][metric]
            if a and not b:cases['fixes'].append(q)
            if b and not a:cases['harms'].append(q)
        paired[metric]=cases
    report['paired'][mode+'_vs_'+baseline]=paired
lines+=['','所有对象计数分母64。覆盖面板不是自然分布估计；默认值类型冲突使P1成为特定政策敏感性读出。',
        '幅度按schema字段数预定义，不按答案数缩放；不能挑最高格宣称无偏部署成绩。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
