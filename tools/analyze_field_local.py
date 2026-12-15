"""Separate interface effects from expert increments, including strict assembly failures."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R10_FIELD_LOCAL_20261208'
root=ROOT/'output'/NAME;report={}
modes=('all_planned','target_planned','all_shared','target_shared','no_prefix')


def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]


lines=['# 字段局部接口开发读出','','严格单键完整JSON组装；任何字段结构失败均使整题失败。各题两次生成，非同推理成本。',
       '','|面板|条件|正确/144|结构可组装/144|字段值正确/288|联合生成参考|',
       '|---|---|---:|---:|---:|---:|']
for dataset in ('composition','binding'):
    folder=root/'recovered'/NAME/dataset
    rows={(r['query_id'],r['mode']):r for r in read(folder/'PREDICTIONS.jsonl')}
    fieldrows=read(folder/'FIELDS.jsonl')
    assert len(rows)==144*5 and len(fieldrows)==288*5
    if dataset=='composition':
        refs=read(ROOT/'output/R5_COMPOSITION_20261208/recovered/R5_COMPOSITION_20261208/evidence/PREDICTIONS.jsonl')
        ref={(r['query_id'],r['mode']):r for r in refs}
    else:
        refs=read(ROOT/'output/R9_BINDING_20261208/recovered/R9_BINDING_20261208/binding/PREDICTIONS.jsonl')
        ref={(r['query_id'],'planned' if r['route']=='oracle' else r['route']):r for r in refs}
    summary={'modes':{},'paired':{}}
    for mode in modes:
        chosen=[r for (q,m),r in rows.items() if m==mode];count=Counter()
        baseline='planned' if mode.endswith('planned') else 'shared' if mode.endswith('shared') else 'no_prefix'
        for row in chosen:
            count.update(correct=row['result']['raw_typed_exact'],valid=row['result']['valid'],
                         field_correct=row['field_counts']['field_correct'],field_structural=row['field_counts']['field_structural'],
                         joint_reference=ref[row['query_id'],baseline]['result']['raw_typed_exact'],
                         input_tokens=row['field_counts']['input_tokens'],output_tokens=row['field_counts']['output_tokens'])
        fields=[r for r in fieldrows if r['mode']==mode]
        count['generation_caps']=sum(not r['stream']['terminated'] for r in fields)
        summary['modes'][mode]=dict(counts=dict(count),seconds=sum(r['seconds'] for r in fields),
                                  assembly_failed_ids=[r['query_id'] for r in chosen if r['assembly_errors']])
        lines.append(f"|{dataset}|{mode}|{count['correct']}|{count['valid']}|{count['field_correct']}|{count['joint_reference']}|")
    for new,old in (('target_planned','all_planned'),('target_shared','all_shared'),('target_planned','target_shared'),('all_planned','all_shared')):
        cases={'fixes':[],'harms':[]}
        for q,m in rows:
            if m!=new:continue
            a=rows[q,new]['result']['raw_typed_exact'];b=rows[q,old]['result']['raw_typed_exact']
            if a and not b:cases['fixes'].append(q)
            if b and not a:cases['harms'].append(q)
        summary['paired'][new+'_vs_'+old]=cases
    report[dataset]=summary
lines+=['','“联合参考”来自R5/R9封存输出；局部接口改变任务分解、输出范围和生成次数，其总收益不能全归于专家。',
        'target删除其他前缀也改变位置/长度；冻结接口没有专门训练。未修复表达式、额外键、缺键或说明文本。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
