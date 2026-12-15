"""Audit frozen replays and summarize TRAIN-mean residual interventions."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
NAME='R6_RESIDUAL_MEAN_20261208'
root=ROOT/'output'/NAME
arms=('schema','evidence','shared','shuffled')
modes=('full','mean','centered','shared')


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


report={'arms':{},'interpretation_limits':[
    'TRAIN means, frozen models; no refitting to evaluation data.',
    'Mean-only still uses gold bank assignments and request-dependent shared prefix/base model.',
    'Centering removes energy and shifts the learned input distribution; failure alone does not prove absence of useful variable signal.',
    'Composition panel reuses 60 components / 20 source groups; descriptive counts only.'
]}
lines=['# TRAIN均值残差干预','','full/mean/centered/shared；冻结权重，仅TRAIN拟合各bank均值。',
       '','|适配器|面板|full|mean|centered|shared|mean相对full修复/损害|',
       '|---|---|---:|---:|---:|---:|---:|']
for arm in arms:
    location=root/'recovered'/NAME/arm
    rows={(r['dataset'],r['query_id'],r['mode']):r for r in read(location/'PREDICTIONS.jsonl')}
    assert len(rows)==2*144*4
    parent='R4_INPUT_MATCHED_20261208' if arm in ('schema','evidence') else 'R4_GROUPING_20261208'
    reference={
        'single':read(ROOT/'output'/parent/'recovered'/parent/arm/'FINAL_DEV.jsonl'),
        'composition':read(ROOT/'output/R5_COMPOSITION_20261208/recovered/R5_COMPOSITION_20261208'/arm/'PREDICTIONS.jsonl')
    }
    stats=json.loads((location/'MEANS.json').read_text())['stats']
    for s in stats:
        s['mean_fraction_of_total_energy']=s['mean_energy']/s['average_total_energy'] if s['average_total_energy'] else None
    arm_report={'residual_stats':stats,'datasets':{}}
    for dataset,ref in reference.items():
        ref={(r['query_id'],r['mode']):r for r in ref}
        ids={q for ds,q,mode in rows if ds==dataset}
        assert len(ids)==144
        for mode,oldmode in (('full','planned'),('shared','shared')):
            mismatch=[q for q in ids if rows[dataset,q,mode]['stream']['text']!=ref[q,oldmode]['stream']['text']]
            assert not mismatch,(arm,dataset,mode,'replay mismatch',mismatch)
        counts={}
        for mode in modes:
            c=Counter()
            for q in ids:
                result=rows[dataset,q,mode]['result']
                c.update(n=1,correct=result['raw_typed_exact'],valid=result['valid'],correct_fields=len(result['correct_fields']))
            counts[mode]=dict(c)
        paired={}
        for mode in ('mean','centered'):
            paired[mode]={}
            for baseline in ('full','shared'):
                cases={'fixes':[],'harms':[],'changed_text':[]}
                for q in sorted(ids):
                    old=rows[dataset,q,baseline];new=rows[dataset,q,mode]
                    oldok=old['result']['raw_typed_exact'];newok=new['result']['raw_typed_exact']
                    if newok and not oldok:cases['fixes'].append(q)
                    if oldok and not newok:cases['harms'].append(q)
                    if old['stream']['text']!=new['stream']['text']:cases['changed_text'].append(q)
                paired[mode][baseline]={k:dict(n=len(v),query_ids=v) for k,v in cases.items()}
        arm_report['datasets'][dataset]=dict(counts=counts,paired=paired,replay_verified=True)
        p=paired['mean']['full']
        lines.append('|'+ '|'.join([arm,dataset]+[str(counts[m]['correct'])+'/144' for m in modes]+[f"{p['fixes']['n']}/{p['harms']['n']}"] )+'|')
    report['arms'][arm]=arm_report
lines+=['','full/shared已与R4/R5完整文本逐字校验。均值分量能量比例和配对query_id见ANALYSIS.json。',
        'mean仍使用金标bank与读取请求的共享路径；centered同时减少能量并造成训练分布偏移。不能仅据消融分数断言专家是否独立计算。',
        '组合144题重复使用60组件/20源组，以上为开发描述计数，不计算独立样本显著性。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
