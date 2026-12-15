"""Read fixed seven-cell prefix experiment without selecting a winner."""
from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R15_GLOBAL_PREFIX_20261208';root=ROOT/'output'/NAME
plan=json.loads((root/'PLAN.json').read_text());report={}
lines=['# 单个全局前缀对照','','同一冻结共享常量，无金标路由或字段计划；全部完整调用生成。',
       '','|面板|模式|严格正确|数值语义正确|P1语义正确|合法JSON|上限截断|相对原逐字段共享修复/损害|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
modes=('no_prefix','field_shared','field_adapted','global_shared','global_adapted','global_constant','global_zero')
for dataset,n,replays in [('native',64,192),('composition',144,432),('binding',144,288)]:
    folder=root/'recovered'/NAME/dataset
    loaded=json.loads((folder/'LOADED.json').read_text());assert loaded['experts_sha256']==plan['expert_sha256']
    readout=json.loads((folder/'READOUT.json').read_text());assert readout['reference_text_replays']==replays
    rows=[json.loads(x) for x in (folder/'PREDICTIONS.jsonl').read_text(encoding='utf-8').splitlines()]
    bykey={(r['query_id'],r['mode']):r for r in rows};assert len(bykey)==len(rows)==n*7
    summary={'readout':readout,'modes':{}}
    for mode in modes:
        count=Counter();strata=defaultdict(Counter);pairs={b:{'fixes':[],'harms':[]} for b in ('field_shared','global_shared','no_prefix')}
        for row in rows:
            if row['mode']!=mode:continue
            s=row['result'];q=row['query_id']
            metrics=dict(n=1,raw=s['raw_typed_exact'],semantic=s['raw_semantic'],p1_semantic=s['p1_semantic'],
                         valid=s['valid'],caps=not row['stream']['terminated'],correct_fields=len(s['correct_fields']))
            count.update(metrics)
            group='one' if row['schema_fields']==1 else 'two_to_four' if row['schema_fields']<=4 else 'five_plus'
            strata[group].update(metrics)
            for baseline,p in pairs.items():
                old=bykey[q,baseline]['result']['raw_typed_exact']
                if s['raw_typed_exact'] and not old:p['fixes'].append(q)
                if old and not s['raw_typed_exact']:p['harms'].append(q)
        assert count['n']==n
        summary['modes'][mode]=dict(counts=dict(count),by_schema_fields=dict(strata),paired=pairs)
        p=pairs['field_shared']
        lines.append('|'+dataset+'|'+mode+'|'+'|'.join(str(count[k]) for k in ('raw','semantic','p1_semantic','valid','caps'))+f"|{len(p['fixes'])}/{len(p['harms'])}|")
    report[dataset]=summary
lines+=['','native分母64，其余144；都是既有开发面板。仅比较预定控制，不按最大格重新选择权重。',
        'global_shared也改变共享状态聚合/长度/位置，纯常量与零token进一步分离内容效应；并非仅删除重复常量的单变量干预。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
