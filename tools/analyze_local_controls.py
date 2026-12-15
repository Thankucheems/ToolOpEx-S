"""Position-preserving residual ablation and trained constant shared comparison."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R12_LOCAL_CONTROLS_V2_20261208';root=ROOT/'output'/NAME
selection=json.loads((ROOT/'output/R11_CALIB_LR_20261208/SELECTION.json').read_text())


def read(path):
    return {(r['query_id'],r['mode']):r for r in map(json.loads,path.read_text(encoding='utf-8').splitlines())}


report={};lines=['# 局部接口的强共享与内容控制','','dense的all/target复用R10封存输出，other_experts_off为本轮新干预；常量模型由R11 CALIB选择。',
                '','|面板|适配器|前缀条件|正确/144|可组装/144|字段正确/288|',
                '|---|---|---|---:|---:|---:|']
for dataset in ('composition','binding'):
    allrows={};summary={'models':{},'paired':{}}
    for group in ('dense','semantic','shared','shuffled'):
        folder=root/'recovered'/NAME/(group+'_'+dataset)
        rows=read(folder/'PREDICTIONS.jsonl')
        fieldrows=[json.loads(x) for x in (folder/'FIELDS.jsonl').read_text(encoding='utf-8').splitlines()]
        loaded=json.loads((folder/'LOADED.json').read_text())
        if group=='dense':
            prior=ROOT/'output/R10_FIELD_LOCAL_20261208/recovered/R10_FIELD_LOCAL_20261208'/dataset
            assert loaded['experts_sha256']==json.loads((prior/'LOADED.json').read_text())['experts_sha256']
            rows.update({k:r for k,r in read(prior/'PREDICTIONS.jsonl').items() if k[1] in ('all_planned','target_planned')})
            fieldrows.extend(r for r in map(json.loads,(prior/'FIELDS.jsonl').read_text(encoding='utf-8').splitlines()) if r['mode'] in ('all_planned','target_planned'))
        else:assert loaded['experts_sha256']==selection['groups'][group]['selected']['checkpoint_sha256']
        assert len(rows)==144*3
        allrows[group]=rows;summary['models'][group]={}
        for mode in ('all_planned','other_experts_off','target_planned'):
            counts=Counter()
            for (q,m),row in rows.items():
                if m!=mode:continue
                counts.update(n=1,correct=row['result']['raw_typed_exact'],valid=row['result']['valid'],field_correct=row['field_counts']['field_correct'])
            assert counts['n']==144
            counts['generation_caps']=sum(not r['stream']['terminated'] for r in fieldrows if r['mode']==mode)
            summary['models'][group][mode]=dict(counts)
            lines.append(f"|{dataset}|{group}|{mode}|{counts['correct']}|{counts['valid']}|{counts['field_correct']}|")
    comparisons=[]
    for group in allrows:
        comparisons.extend([(group,'other_experts_off',group,'all_planned'),(group,'target_planned',group,'all_planned')])
    for mode in ('all_planned','target_planned','other_experts_off'):
        comparisons.append(('semantic',mode,'shared',mode))
        comparisons.append(('semantic',mode,'shuffled',mode))
    for newgroup,newmode,oldgroup,oldmode in comparisons:
        cases={'fixes':[],'harms':[]}
        for (q,mode),row in allrows[newgroup].items():
            if mode!=newmode:continue
            a=row['result']['raw_typed_exact'];b=allrows[oldgroup][q,oldmode]['result']['raw_typed_exact']
            if a and not b:cases['fixes'].append(q)
            if b and not a:cases['harms'].append(q)
        summary['paired'][newgroup+'/'+newmode+'_vs_'+oldgroup+'/'+oldmode]=cases
    report[dataset]=summary
lines+=['','other_experts_off保留全部共享字段状态、token数量和位置，只删除非目标残差；target同时移除非目标token。',
        '生成达上限次数见ANALYSIS.json；例如语义常量binding的other_off有72个value_0复制字段发生重复文本并达128 token上限。',
        '语义常量9216参数、共享常量3072参数，尚非等参数比较；重复DEV面板与单训练顺序仅提供探索证据。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
