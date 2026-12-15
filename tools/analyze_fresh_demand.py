from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.scoring import evaluate
from opex.field_local_probe import assemble
from opex.demand_router import compatible_bank

NAME='R27_FRESH_DEMAND_20261208';root=ROOT/'output'/NAME;recovered=root/'recovered'/NAME
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

plan=jr(root/'PLAN.json');frozen=plan['frozen'];source=ROOT/'data/FRESH_DEMAND_V1/DEV_FRESH.jsonl';rows=read(source)
manifest=jr(source.parent/'MANIFEST.json');assert len(rows)==192 and sha(source)==manifest['sha256'][source.name]
by_q={r['query_id']:r for r in rows};assert len(by_q)==192
anchor=recovered/plan['jobs'][0]['name'];live=jr(anchor/'LIVE_POLICY_CHECK.json');assert len(live)==32 and all(r['exact_text_replay'] for r in live)
policies=read(anchor/'ROUTING.jsonl');heads=sorted({r['head'] for r in policies});assert len(heads)==3
route={(r['head'],r['query_id']):r for r in policies};assert len(route)==576
classification={}
for name in heads:
    counts=Counter();by_stratum=defaultdict(Counter)
    for r in rows:
        p=route[name,r['query_id']];assert p['target']==r['demand_class'] and p['field']==r['target_field']
        assert p['bank']==compatible_bank(p['prediction'],r['tool']['parameters'][r['target_field']])
        active=p['bank']>=0;metrics=dict(n=1,correct=p['prediction']==r['demand_class'],active=active,
            false_activation=active and not r['positive'],missed_activation=not active and r['positive'])
        counts.update(metrics);by_stratum[r['profile']+'/'+('distractor' if r['distractor'] else 'direct')].update(metrics)
    classification[name]=dict(counts=dict(counts),strata=dict(by_stratum),raw=jr(anchor/(name+'_CLASSIFICATION.json')))

def mode_cache(folder,mode):
    selected=[r for r in read(folder/'PREDICTIONS.jsonl') if r['mode']==mode]
    result={r['query_id']:r['stream'] for r in selected};assert len(result)==len(selected)==192;return result
shared=mode_cache(anchor,'shared');no_prefix=mode_cache(anchor,'no_prefix')

def summarize(streams):
    counts=Counter();by_stratum=defaultdict(Counter);families=defaultdict(Counter);pairs=defaultdict(list);correct={}
    for r in rows:
        q=r['query_id'];field=r['target_field'];stream=streams[q];value,error=assemble({field:stream['text']})
        score=evaluate(stream['text'],r['arguments'],{field:r['tool']['parameters'][field]})
        ok=bool(score['raw_typed_exact'] and value is not None);correct[q]=ok
        metrics=dict(n=1,correct=ok,structural=value is not None,caps=not stream['terminated'])
        counts.update(metrics);families[r['family_id']].update(metrics)
        for key in (('positive' if r['positive'] else 'negative'),r['profile'],('distractor' if r['distractor'] else 'direct'),
                    r['profile']+'/'+('positive' if r['positive'] else 'negative')+'/'+('distractor' if r['distractor'] else 'direct')):
            by_stratum[key].update(metrics)
        pairs[r['pair_id']].append(ok)
    assert len(pairs)==96 and all(len(x)==2 for x in pairs.values())
    return dict(counts=dict(counts),strata=dict(by_stratum),families=dict(families),pair_both_correct=sum(all(x) for x in pairs.values()),pair_n=len(pairs)),correct

baseline,base_ok=summarize(shared);plain,_=summarize(no_prefix);report={}
lines=['# 冻结候选的新成对需求探针','','8新schema family、96对、192题；模型在构造请求前冻结，非TEST，目标字段已给定。正负依赖，路由/专家种子不增加独立样本数。',
       '',f'首锚32次实际路由生成与缓存路径全文一致；数据SHA {sha(source)}。',
       '','|路由头|分类正确/192|启用字段|负例误启用/96|正例漏启用/96|','|---|---:|---:|---:|---:|']
for name,v in classification.items():
    c=v['counts'];lines.append('|'+name+'|'+'|'.join(str(c[k]) for k in ('correct','active','false_activation','missed_activation'))+'|')
lines+=['','|模型/模式|总正确/192|正例/96|负例/96|双题均对/96|结构/192|对共享修复/损害|','|---|---:|---:|---:|---:|---:|---:|']
for name,v in [('frozen_shared',baseline),('no_prefix',plain)]:
    lines.append(f'|{name}|{v["counts"]["correct"]}|{v["strata"]["positive"]["correct"]}|{v["strata"]["negative"]["correct"]}|{v["pair_both_correct"]}|{v["counts"]["structural"]}|—|')
with (root/'REPLAY_PREDICTIONS.jsonl').open('w',encoding='utf-8') as f:
    for m in frozen['models']:
        name='pair_'+m['group']+'_'+str(m['seed']);folder=recovered/name;meta=jr(folder/'LOADED.json')
        assert meta['experts_sha256']==m['sha256'] and meta['base_sha256']==m['base_sha256'] and meta['data_sha256']==sha(source)
        assert meta['frozen_candidates_sha256']==manifest['frozen_candidates_sha256'] and meta['trainable_parameters']==0
        adapted=mode_cache(folder,'adapted');results={}
        for mode in ['type_adapted']+heads:
            streams=adapted if mode=='type_adapted' else {q:(adapted[q] if route[mode,q]['bank']>=0 else shared[q]) for q in by_q}
            summary,correct=summarize(streams)
            summary['paired_vs_shared']=dict(fixes=[q for q in by_q if correct[q] and not base_ok[q]],harms=[q for q in by_q if base_ok[q] and not correct[q]])
            results[mode]=summary;c=summary['counts'];s=summary['strata'];p=summary['paired_vs_shared']
            lines.append(f'|{name}/{mode}|{c["correct"]}|{s["positive"]["correct"]}|{s["negative"]["correct"]}|{summary["pair_both_correct"]}|{c["structural"]}|{len(p["fixes"])}/{len(p["harms"])}|')
            for q,stream in streams.items():f.write(json.dumps(dict(model=name,mode=mode,query_id=q,text=stream['text'],correct=correct[q]),ensure_ascii=False)+'\n')
        report[name]=results
lines+=['','分profile、direct/distractor、正负、family及配对修复/损害见ANALYSIS.json。日期/百分比不在本轮范围，不能从本轮扩展相应泛化主张。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(classification=classification,baseline=baseline,no_prefix=plain,models=report,
    live_policy_checks=live,features=jr(anchor/'FEATURES.json')),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
