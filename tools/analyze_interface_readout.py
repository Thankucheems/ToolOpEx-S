"""All interface seeds versus their same-order original-training controls."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R20_INTERFACE_READOUT_20261208';root=ROOT/'output'/NAME
plan=json.loads((root/'PLAN.json').read_text());report={};cache={};replays=Counter()
def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
def subset(rr,mode):
    selected=[r for r in rr if r['mode']==mode];d={r['query_id']:r for r in selected};assert len(d)==len(selected)==144
    return d
def count(rr):return dict(n=len(rr),correct=sum(r['result']['raw_typed_exact'] for r in rr.values()),valid=sum(r['result']['valid'] for r in rr.values()))
def paired(a,b):
    assert a.keys()==b.keys()
    return {k:[q for q in a if bool(a[q]['result']['raw_typed_exact'])==av and bool(b[q]['result']['raw_typed_exact'])==bv]
            for k,av,bv in [('fixes',True,False),('harms',False,True)]}
lines=['# 匹配接口训练：全部种子读出','','所有分母144；未选最佳模型。A=单字段加目标指令，B=双字段上下文目标单前缀训练。',
       '','|接口|种子|组|single普通接口|局部composition|局部binding|', '|---|---|---|---:|---:|---:|']
for index,m in enumerate(plan['models']):
    folder=root/'recovered'/NAME/m['arm'];loaded=json.loads((folder/'LOADED.json').read_text())
    assert loaded['experts_sha256']==m['sha256'] and loaded['base_sha256']==m['base_sha256']
    assert loaded['delta_metadata']['interface']==m['interface'] and loaded['trainable_parameters']==0
    oldroot=ROOT/'output/R17_REPLICATION_READOUT_20261208/recovered/R17_REPLICATION_READOUT_20261208'/(m['group']+'_'+str(m['seed']))
    metrics={};diffs={}
    for dataset in ('single','composition','binding'):
        file=Path('FINAL_DEV.jsonl') if dataset=='single' else Path('local_'+dataset)/'PREDICTIONS.jsonl'
        mode='planned' if dataset=='single' else 'target_planned'
        rows=read(folder/file);current=subset(rows,mode);old=subset(read(oldroot/file),mode)
        metrics[dataset]=count(current);diffs[dataset]=paired(current,old)
        cache[m['interface'],m['seed'],m['group'],dataset]=current
        if index==0:
            for frozen_mode in (('shared','no_prefix') if dataset=='single' else ('target_shared','no_prefix')):
                a=subset(rows,frozen_mode);b=subset(read(oldroot/file),frozen_mode)
                for q in a:
                    if dataset=='single':assert a[q]['stream']['text']==b[q]['stream']['text']
                    else:assert a[q]['field_outputs']==b[q]['field_outputs']
                replays[dataset]+=len(a)
        if m['group']=='semantic' and dataset!='single':
            current=subset(read(folder/('type_route_'+dataset)/'PREDICTIONS.jsonl'),'target_planned')
            old=subset(read(oldroot/('type_route_'+dataset)/'PREDICTIONS.jsonl'),'target_planned')
            metrics['type_route_'+dataset]=count(current);diffs['type_route_'+dataset]=paired(current,old)
            cache[m['interface'],m['seed'],'semantic_type_route',dataset]=current
    report[m['arm']]=dict(counts=metrics,paired_vs_original_training=diffs)
    lines.append(f'|{m["interface"]}|{m["seed"]}|{m["group"]}|'+ '|'.join(str(metrics[d]['correct']) for d in ('single','composition','binding'))+'|')
    if m['group']=='semantic':lines.append(f'|{m["interface"]}|{m["seed"]}|semantic+类型路线|—|{metrics["type_route_composition"]["correct"]}|{metrics["type_route_binding"]["correct"]}|')
pairs={}
for interface in ('target_single','target_pair'):
    for seed in (20261208,20261209,20261210):
        for dataset in ('single','composition','binding'):
            for a,b in [('semantic','shared'),('type','shared'),('semantic','type')]:
                pairs[f'{interface}/{seed}/{dataset}/{a}_vs_{b}']=paired(cache[interface,seed,a,dataset],cache[interface,seed,b,dataset])
            for group in ('semantic','shared','type'):
                if interface=='target_pair':pairs[f'pair_vs_single/{seed}/{dataset}/{group}']=paired(cache[interface,seed,group,dataset],cache['target_single',seed,group,dataset])
lines+=['','B已见过双字段组合训练，不能称从单字段零样本组合；相同监督目标数不意味着相同输入token量。',
        'CALIB采用各自训练接口，表内single故意保留普通完整调用接口；所有局部对照与R17一致。',
        '冻结控制只对首个锚模型全文重放，其余模型核验同一基座来源，仅生成改变的学习路径，减少重复计算。',
        '结果仍来自既有开发面板，训练种子不增加独立样本，原生迁移须另行检查。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(models=report,paired=pairs,frozen_control_replays=dict(replays)),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
