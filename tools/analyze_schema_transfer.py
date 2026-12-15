from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R23_SCHEMA_TRANSFER_20261208';root=ROOT/'output'/NAME
plan=json.loads((root/'PLAN.json').read_text());anchor=root/'recovered'/NAME/plan['models'][0]['name']
def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
def subset(rows,mode):
    selected=[r for r in rows if r['mode']==mode];d={r['query_id']:r for r in selected};assert len(d)==len(selected)==84
    return d
def paired(a,b):
    assert a.keys()==b.keys()
    return {k:[q for q in a if bool(a[q]['result']['raw_typed_exact'])==av and bool(b[q]['result']['raw_typed_exact'])==bv]
            for k,av,bv in [('fixes',True,False),('harms',False,True)]}
baseline=subset(read(anchor/'PREDICTIONS.jsonl'),'shared');report={};cache={}
lines=['# 新真实schema上的合成操作值迁移','','84题，13个新family，24个复用操作输入组；目标字段已给定，不是完整调用或API成功率。',
       '','|模型/种子|模式|正确/84|严格单键结构/84|截断|对冻结共享修复/损害|','|---|---|---:|---:|---:|---:|']
for i,m in enumerate(plan['models']):
    folder=root/'recovered'/NAME/m['name'];loaded=json.loads((folder/'LOADED.json').read_text());assert loaded['experts_sha256']==m['sha256'] and loaded['base_sha256']==m['base_sha256']
    rows=read(folder/'PREDICTIONS.jsonl');modes=['planned']+(['type_route'] if m['group']=='semantic' else [])+(['shared','no_prefix'] if i==0 else [])
    model={}
    for mode in modes:
        selected=subset(rows,mode);count=Counter();ops=defaultdict(Counter);families=defaultdict(Counter);strata=defaultdict(Counter)
        for r in selected.values():
            metrics=dict(n=1,correct=r['result']['raw_typed_exact'],structural=r['structural'],caps=not r['stream']['terminated'])
            count.update(metrics);ops[r['operation']].update(metrics);families[r['family_id']].update(metrics)
            bin='one' if r['schema_fields']==1 else 'two_to_five' if r['schema_fields']<=5 else 'six_plus';strata[bin].update(metrics)
        pairs=paired(selected,baseline);model[mode]=dict(counts=dict(count),operations=dict(ops),families=dict(families),schema_size=dict(strata),paired_vs_shared=pairs)
        cache[m['name'],mode]=selected
        lines.append(f'|{m["name"]}|{mode}|{count["correct"]}|{count["structural"]}|{count["caps"]}|{len(pairs["fixes"])}/{len(pairs["harms"])}|')
    report[m['name']]=model
pairs={}
for seed in (20261208,20261209,20261210):
    shared=cache['pair_shared_'+str(seed),'planned']
    for group,mode in [('semantic','planned'),('semantic','type_route'),('type','planned')]:
        name='pair_'+group+'_'+str(seed);pairs[name+'/'+mode+'_vs_pair_shared']=paired(cache[name,mode],shared)
    pairs['pair_vs_joint_shared/'+str(seed)]=paired(shared,cache['joint_shared_'+str(seed),'planned'])
lines+=['','copy/add/subtract/date/lowercase各16，percent仅4且来自一个family；分操作/分family计数见ANALYSIS.json，不能把总数当均衡六类独立样本。',
        'semantic planned使用Oracle操作组；type_route只读目标schema类型。所有模型由此前CALIB合同确定，不按此probe挑选。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(models=report,paired=pairs),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
