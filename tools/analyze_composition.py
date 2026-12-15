"""Composition errors conditioned on component competence, without iid claims."""
from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NAME='R5_COMPOSITION_20261208';root=ROOT/'output'/NAME
data={r['query_id']:r for r in map(json.loads,(ROOT/'data/CONTROLLED_COMPOSITION_V1/DEV_COMPOSITION.jsonl').read_text().splitlines())}
solo={};predictions={}
for arm in ('schema','evidence','shared','shuffled'):
    parent='R4_INPUT_MATCHED_20261208' if arm in ('schema','evidence') else 'R4_GROUPING_20261208'
    path=ROOT/'output'/parent/'recovered'/parent/arm/'FINAL_DEV.jsonl'
    solo[arm]={r['query_id']:r['result']['raw_typed_exact'] for r in map(json.loads,path.read_text().splitlines()) if r['mode']=='planned'}
    path=root/'recovered'/NAME/arm/'PREDICTIONS.jsonl'
    predictions[arm]={(r['query_id'],r['mode']):r for r in map(json.loads,path.read_text().splitlines())}
    assert len(predictions[arm])==len(data)*3
common={q for q,r in data.items() if all(solo[a][s] for a in solo for s in r['source_query_ids'])}
report={'common_component_eligible_n':len(common),'arms':{},'warning':'144 combinations reuse 60 components / 20 source groups; descriptive exploratory counts'}
lines=['# 双字段组合开发探针','',report['warning'],'','|适配器|planned正确|无专家前缀|无前缀|自身两组件均正确时组合正确/题数|共同组件正确子集|','|---|---:|---:|---:|---:|---:|']
for arm,rows in predictions.items():
    eligible={q for q,r in data.items() if all(solo[arm][s] for s in r['source_query_ids'])}
    counts=Counter();failures=[];pairs=defaultdict(Counter)
    for (q,mode),row in rows.items():
        correct=row['result']['raw_typed_exact'];counts[mode]+=correct
        if mode!='planned':continue
        counts['valid']+=row['result']['valid'];counts['correct_fields']+=len(row['result']['correct_fields'])
        counts['eligible_correct']+=q in eligible and correct
        counts['common_correct']+=q in common and correct
        pair='/'.join(data[q]['operations_by_field'].values())
        pairs[pair].update(n=1,correct=correct)
        if q in eligible and not correct:failures.append(q)
    for mode in ('shared','no_prefix'):
        diffs=[q for q in data if rows[q,mode]['stream']['text']!=predictions['schema'][q,mode]['stream']['text']]
        assert not diffs,('Common frozen control differed',arm,mode,diffs)
    report['arms'][arm]=dict(counts=dict(counts),eligible_n=len(eligible),composition_failures=failures,by_pair=dict(pairs))
    lines.append(f"|{arm}|{counts['planned']}/144|{counts['shared']}/144|{counts['no_prefix']}/144|{counts['eligible_correct']}/{len(eligible)}|{counts['common_correct']}/{len(common)}|")
report['paired_vs_shared']={}
for arm in ('schema','evidence','shuffled'):
    counts=Counter()
    for q in data:
        old=predictions['shared'][q,'planned']['result']['raw_typed_exact'];new=predictions[arm][q,'planned']['result']['raw_typed_exact']
        counts['fixes']+=new and not old;counts['harms']+=old and not new
    report['paired_vs_shared'][arm]=dict(counts)
lines+=['','所有适配器的冻结shared/no_prefix完整输出一致。按共同组件正确子集比较可减少单项能力差异，但不是独立确认试验。',
        '逐组合、失败query_id及相对单共享专家的配对修复/损害见ANALYSIS.json。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({a:dict(counts=r['counts'],eligible_n=r['eligible_n']) for a,r in report['arms'].items()},indent=2))
