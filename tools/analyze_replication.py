"""All-seed paired readout with exact frozen controls and historical replays."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R17_REPLICATION_READOUT_20261208';root=ROOT/'output'/NAME
plan=json.loads((root/'PLAN.json').read_text());report={};cached={};replays=Counter()
lines=['# 类型/语义/共享三种训练顺序复现','','每种子固定final432，不选最佳种子；以下都是既有DEV面板，分母144。',
       '','|种子|训练分组|单字段正确|局部组合正确|局部角色交换正确|', '|---|---|---:|---:|---:|']


def rows(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
def oldfile(run,arm,name):return ROOT/'output'/run/'recovered'/run/arm/name
def chosen(records,mode,key='mode'):return {r['query_id']:r for r in records if r[key]==mode}
def replay(current,old,field):
    assert current.keys()==old.keys()
    for q in current:assert current[q][field]==old[q][field],('Replay mismatch',q,field)
    return len(current)
def summary(records):
    c=Counter()
    for r in records.values():c.update(n=1,correct=r['result']['raw_typed_exact'],valid=r['result']['valid'])
    assert c['n']==144
    return dict(c)
def paired(a,b):
    assert a.keys()==b.keys()
    return {label:[q for q in a if a[q]['result']['raw_typed_exact']==av and b[q]['result']['raw_typed_exact']==bv]
            for label,av,bv in [('fixes',True,False),('harms',False,True)]}


base_single=rows(oldfile('R8_CONSTANT_20261208','semantic','FINAL_DEV.jsonl'))
for model in plan['models']:
    seed,group=model['seed'],model['group'];name=group+'_'+str(seed);folder=root/'recovered'/NAME/name
    loaded=json.loads((folder/'LOADED.json').read_text());assert loaded['experts_sha256']==model['sha256']
    assert loaded['base_sha256']==model['base_sha256'] and loaded['trainable_parameters']==0
    single=rows(folder/'FINAL_DEV.jsonl')
    for mode in ('shared','no_prefix'):
        now,old=chosen(single,mode),chosen(base_single,mode)
        assert now.keys()==old.keys()
        for q in now:assert now[q]['stream']['text']==old[q]['stream']['text']
        replays['single_frozen']+=len(now)
    if seed==20261208 and group!='type':
        old=chosen(rows(oldfile('R8_CONSTANT_20261208',group,'FINAL_DEV.jsonl')),'planned')
        now=chosen(single,'planned')
        for q in now:assert now[q]['stream']['text']==old[q]['stream']['text']
        replays['single_historical']+=len(now)
    counts={'single':summary(chosen(single,'planned'))};cached[seed,group,'single']=chosen(single,'planned')
    for dataset in ('composition','binding'):
        local=rows(folder/('local_'+dataset)/'PREDICTIONS.jsonl');planned=chosen(local,'target_planned')
        frozen=rows(oldfile('R10_FIELD_LOCAL_20261208',dataset,'PREDICTIONS.jsonl'))
        for mode in ('target_shared','no_prefix'):
            replays['local_frozen']+=replay(chosen(local,mode),chosen(frozen,mode),'field_outputs')
        if seed==20261208 and group!='type':
            old=chosen(rows(oldfile('R12_LOCAL_CONTROLS_V2_20261208',group+'_'+dataset,'PREDICTIONS.jsonl')),'target_planned')
            replays['local_historical']+=replay(planned,old,'field_outputs')
        counts[dataset]=summary(planned);cached[seed,group,dataset]=planned
        if group=='semantic':
            type_rows=chosen(rows(folder/('type_route_'+dataset)/'PREDICTIONS.jsonl'),'target_planned')
            counts['type_route_'+dataset]=summary(type_rows);cached[seed,'semantic_type_route',dataset]=type_rows
            if seed==20261208:
                old=chosen(rows(oldfile('R14_LOCAL_ROUTING_20261208',dataset,'PREDICTIONS.jsonl')),'type_rule','route')
                replays['type_route_historical']+=replay(type_rows,old,'field_outputs')
    report[name]=counts
    lines.append(f'|{seed}|{group}|'+ '|'.join(str(counts[d]['correct']) for d in ('single','composition','binding'))+'|')
    if group=='semantic':lines.append(f'|{seed}|semantic+类型路线|—|{counts["type_route_composition"]["correct"]}|{counts["type_route_binding"]["correct"]}|')

pairs={}
for seed in (20261208,20261209,20261210):
    for dataset in ('single','composition','binding'):
        for a,b in [('semantic','shared'),('type','shared'),('semantic','type')]+([] if dataset=='single' else [('semantic','semantic_type_route')]):
            pairs[f'{seed}/{dataset}/{a}_vs_{b}']=paired(cached[seed,a,dataset],cached[seed,b,dataset])
lines+=['','语义Oracle需要操作组，semantic+类型路线和type训练只按schema选bank；局部输出需要两次生成。',
        'R15一次联合生成共享全局提示为组合115、角色交换122（纯常量123），应作为不同成本的强共享参考；此表只检验固定局部接口内的训练顺序稳定性。',
        '三种子不是新数据，不能把432个重复题当独立样本；类型与操作族仍相关，原生迁移问题仍未解决。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(models=report,paired=pairs,replays=dict(replays)),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
