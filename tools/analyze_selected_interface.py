"""Combine reused high-LR and newly evaluated low-LR models, retaining every seed."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];root=ROOT/'output/R21_INTERFACE_LR_20261208'
selection=json.loads((root/'SELECTION.json').read_text());models=selection['models'];assert len(models)==18
def folder(run,arm):return ROOT/'output'/run/'recovered'/run/arm
def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
def choose(rr,mode):
    rows=[r for r in rr if r['mode']==mode];d={r['query_id']:r for r in rows};assert len(d)==len(rows)==144
    return d
def count(d):return dict(correct=sum(r['result']['raw_typed_exact'] for r in d.values()),valid=sum(r['result']['valid'] for r in d.values()))
def paired(a,b):
    assert a.keys()==b.keys()
    return {name:[q for q in a if bool(a[q]['result']['raw_typed_exact'])==av and bool(b[q]['result']['raw_typed_exact'])==bv]
            for name,av,bv in [('fixes',True,False),('harms',False,True)]}
report={};cache={};lines=['# 跨种子CALIB选择后接口读出','','所有分母144；每接口/分组三个种子共用同一所选学习率，不选种子。',
                        '','|接口|种子|组|LR|single|局部组合|局部角色交换|','|---|---|---|---:|---:|---:|---:|']
for m in models:
    run='R20_INTERFACE_READOUT_20261208' if m['parent']=='R19_INTERFACE_TRAIN_20261208' else 'R22_SELECTED_INTERFACE_READOUT_20261208'
    base=folder(run,m['arm']);old=folder('R20_INTERFACE_READOUT_20261208',m['arm'])
    loaded=json.loads((base/'LOADED.json').read_text());assert loaded['experts_sha256']==m['sha256'] and loaded['base_sha256']==m['base_sha256']
    scores={};diffs={}
    for dataset in ('single','composition','binding'):
        path=Path('FINAL_DEV.jsonl') if dataset=='single' else Path('local_'+dataset)/'PREDICTIONS.jsonl'
        mode='planned' if dataset=='single' else 'target_planned'
        current=choose(read(base/path),mode);prior=choose(read(old/path),mode)
        scores[dataset]=count(current);diffs[dataset]=paired(current,prior);cache[m['interface'],m['seed'],m['group'],dataset]=current
        if m['group']=='semantic' and dataset!='single':
            current=choose(read(base/('type_route_'+dataset)/'PREDICTIONS.jsonl'),'target_planned')
            scores['type_route_'+dataset]=count(current)
    report[m['arm']]=dict(lr=m['lr'],counts=scores,paired_vs_high_lr=diffs)
    lines.append(f'|{m["interface"]}|{m["seed"]}|{m["group"]}|{m["lr"]}|'+ '|'.join(str(scores[d]['correct']) for d in ('single','composition','binding'))+'|')
    if m['group']=='semantic':lines.append(f'|{m["interface"]}|{m["seed"]}|semantic+类型路线|{m["lr"]}|—|{scores["type_route_composition"]["correct"]}|{scores["type_route_binding"]["correct"]}|')
pairs={}
for interface in ('target_single','target_pair'):
    for seed in (20261208,20261209,20261210):
        for dataset in ('single','composition','binding'):
            for a,b in [('semantic','shared'),('type','shared'),('semantic','type')]:
                pairs[f'{interface}/{seed}/{dataset}/{a}_vs_{b}']=paired(cache[interface,seed,a,dataset],cache[interface,seed,b,dataset])
replays=0
new=[m for m in models if m['parent']=='R21_INTERFACE_LR_20261208']
if new:
    anchor=folder('R22_SELECTED_INTERFACE_READOUT_20261208',new[0]['arm'])
    reference=folder('R20_INTERFACE_READOUT_20261208','target_single_semantic_20261208')
    for dataset in ('single','composition','binding'):
        path=Path('FINAL_DEV.jsonl') if dataset=='single' else Path('local_'+dataset)/'PREDICTIONS.jsonl'
        for mode in (('shared','no_prefix') if dataset=='single' else ('target_shared','no_prefix')):
            a,b=choose(read(anchor/path),mode),choose(read(reference/path),mode)
            for q in a:
                assert (a[q]['stream']['text'] if dataset=='single' else a[q]['field_outputs'])==(b[q]['stream']['text'] if dataset=='single' else b[q]['field_outputs'])
            replays+=len(a)
lines+=['','新增所选模型之外复用R20，不重复评估旧权重。只有CALIB参与学习率选择，DEV仍是反复使用的开发面板，不是确认TEST。',
        '两档学习率敏感性不证明达到最优训练；B见过双字段训练，且不同接口输入token量不同。','']
(root/'SELECTED_ANALYSIS.json').write_text(json.dumps(dict(models=report,paired=pairs,new_anchor_control_replays=replays),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'SELECTED_READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
