"""Pair-level field-role analysis; no independence assumptions for reused operands."""
from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R9_BINDING_20261208'
root=ROOT/'output'/NAME;folder=root/'recovered'/NAME/'binding'
rows=[json.loads(x) for x in (folder/'PREDICTIONS.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(rows)==144*5
representation=json.loads((folder/'REPRESENTATION.json').read_text())
assert representation['token_multiset_pairs_verified']==72
bykey={(r['query_id'],r['route']):r for r in rows};assert len(bykey)==len(rows)
report={'representation':representation,'routes':{}}
lines=['# 字段角色交换诊断','','72对/144题来自24个DEV数值组；真实tokenizer词袋相同已校验。',
       '','|路线|路由字段正确|JSON正确/144|两个版本均正确/72|相对Oracle修复/损害|',
       '|---|---:|---:|---:|---:|']
for route in ('oracle','bag','contextual','shared','no_prefix'):
    chosen=[r for r in rows if r['route']==route];pairs=defaultdict(list);counts=Counter()
    cases={'fixes':[],'harms':[],'wrong_route_correct':[]}
    for row in chosen:
        q=row['query_id'];oracle=bykey[q,'oracle'];ok=row['result']['raw_typed_exact'];old=oracle['result']['raw_typed_exact']
        pairs[row['pair_id']].append(row)
        counts.update(correct=ok,valid=row['result']['valid'],correct_fields=len(row['result']['correct_fields']))
        if route in ('bag','contextual'):
            matched=row['assignments']==oracle['assignments'];counts['route_all_correct']+=matched
            if matched:assert row['stream']['text']==oracle['stream']['text']
            elif ok:cases['wrong_route_correct'].append(q)
        if ok and not old:cases['fixes'].append(q)
        if old and not ok:cases['harms'].append(q)
    for pair in pairs.values():
        assert len(pair)==2
        counts['both_versions_correct']+=all(r['result']['raw_typed_exact'] for r in pair)
        counts['only_one_version_correct']+=sum(r['result']['raw_typed_exact'] for r in pair)==1
    score=representation['classification'].get(route)
    label=f"{score['correct']}/{score['n']}" if score else '288/288' if route=='oracle' else '—'
    report['routes'][route]=dict(counts=dict(counts),cases=cases)
    lines.append(f"|{route}|{label}|{counts['correct']}|{counts['both_versions_correct']}|{len(cases['fixes'])}/{len(cases['harms'])}|")
checks=representation['checks']
report['bag_invariance']=dict(n_fields=len(checks),invariant=sum(c['bag_prediction_invariant'] for c in checks),
                            max_feature_difference=max(c['max_bag_difference'] for c in checks))
lines+=['',f"bag成对字段预测相同：{report['bag_invariance']['invariant']}/{len(checks)}；最大特征差{report['bag_invariance']['max_feature_difference']:.3g}。",
        '若成对预测相同，copy/arithmetic的字段分类上限为50%；共享3B仍读词序，不能把此界限套到最终JSON。',
        '本探针使用新措辞和重复DEV操作数，contextual失败可能同时含措辞与字段角色分布变化。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
