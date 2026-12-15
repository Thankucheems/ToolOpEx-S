"""Replay nine utility heads against frozen value streams and matched demand heads."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.field_local_probe import assemble
from opex.scoring import equal
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def rec(n):return ROOT/'output'/n/'recovered'/n
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fc(p,mode):return {(r['query_id'],r['field']):r['stream'] for r in read(p) if r['mode']==mode}
def ok(outputs,gold):
    value,_=assemble(outputs);return value is not None and equal(value,gold)

root=ROOT/'output/R31_UTILITY_ROUTER_20261208';fit=jr(root/'FIT_READOUT.json')
records={s:read(ROOT/'data'/folder/file) for s,folder,file in [('NATIVE','NATIVE_DEV_PANEL64','SOURCE.jsonl'),
    ('SCHEMA','SCHEMA_TRANSFER_V1','DEV_SCHEMA_TRANSFER.jsonl'),('COMPOSITION','CONTROLLED_COMPOSITION_V1','DEV_COMPOSITION.jsonl'),
    ('BINDING','CONTROLLED_BINDING_V1','DEV_BINDING.jsonl'),('FRESH','FRESH_DEMAND_V1','DEV_FRESH.jsonl')]}
models={str(m['seed']):m for m in jr(ROOT/'output/R27_FRESH_DEMAND_DESIGN_20261208/FROZEN_MODELS.json')['models'] if m['group']=='semantic'}
native=rec('R24_NATIVE_MATCHED_20261208');schema=rec('R23_SCHEMA_TRANSFER_20261208');fresh=rec('R27_FRESH_DEMAND_20261208')
plans={(r['query_id'],r['plan']):r['plan_keys'] for r in read(native/'legacy_replay/PREDICTIONS.jsonl') if r['mode']=='shared'}
frozen={'NATIVE':fc(native/'legacy_replay/FIELDS.jsonl','shared')}
for split,folder in [('SCHEMA',schema),('FRESH',fresh)]:
    target={r['query_id']:r['target_field'] for r in records[split]}
    frozen[split]={(r['query_id'],target[r['query_id']]):r['stream'] for r in read(folder/'pair_semantic_20261208/PREDICTIONS.jsonl') if r['mode']=='shared'}
for split in ('COMPOSITION','BINDING'):
    frozen[split]=fc(rec('R20_INTERFACE_READOUT_20261208')/('target_single_semantic_20261208/local_'+split.lower()+'/FIELDS.jsonl'),'target_shared')
adapted={}
for seed,m in models.items():
    name='pair_semantic_'+seed;cache={}
    for p in (native/name,schema/name,fresh/name):assert jr(p/'LOADED.json')['experts_sha256']==m['sha256']
    cache['NATIVE']=fc(native/name/'FIELDS.jsonl','adapted')
    for split,folder,mode in [('SCHEMA',schema,'type_route'),('FRESH',fresh,'adapted')]:
        target={r['query_id']:r['target_field'] for r in records[split]}
        cache[split]={(r['query_id'],target[r['query_id']]):r['stream'] for r in read(folder/name/'PREDICTIONS.jsonl') if r['mode']==mode}
    for split in ('COMPOSITION','BINDING'):
        cache[split]=fc(rec('R20_INTERFACE_READOUT_20261208')/(m['arm']+'/type_route_'+split.lower()+'/FIELDS.jsonl'),'target_planned')
    for split in records:assert cache[split].keys()==frozen[split].keys()
    adapted[seed]=cache

demand={}
for seed in (20261208,20261209,20261210):
    rows=read(rec('R26_SCHEMA_DEMAND_20261208')/('routing/contextual_'+str(seed)+'_PREDICTIONS.jsonl'))
    demand[seed]={(r['split'],r['query_id'],r['field']):r['bank']>=0 for r in rows}
    for r in read(fresh/'pair_semantic_20261208/ROUTING.jsonl'):
        if r['head']=='contextual_'+str(seed):
            target=next(row['target_field'] for row in records['FRESH'] if row['query_id']==r['query_id'])
            demand[seed]['FRESH',r['query_id'],target]=r['bank']>=0

report={};live=[];lines=['# 实际效用路由开发读出','','同一冻结上下文特征，三份专家各训练三个效用头，全部保留；CALIB选择epoch/阈值。',
    '“需求路由”使用R26相同顺序种子的头；Oracle合路按字段知道两路正确性，仅作上界。',
    '','|专家/头|CALIB|面板/计划|效用路由|需求路由|全开|共享|Oracle合路|启用字段|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
with (root/'REPLAY_PREDICTIONS.jsonl').open('w',encoding='utf-8') as output:
    for h in fit['heads']:
        name=h['name'];seed=h['expert'].split('_')[-1];folder=root/'heads'/name
        assert sha(folder/'HEAD.pt')==h['checkpoint_sha256'] and sha(folder/'PREDICTIONS.jsonl')==h['predictions_sha256']
        pred=read(folder/'PREDICTIONS.jsonl');lookup={(r['split'],r['query_id'],r['field']):r for r in pred};assert len(lookup)==len(pred)
        summaries={}
        for split,rows in records.items():
            assert {(q,k) for s,q,k in lookup if s==split}==frozen[split].keys()
            src={r['query_id']:r for r in rows}
            # Live checks are sampled by policy branch, independent of gold correctness.
            for enabled in (False,True):
                choices=sorted((q,k) for q,k in frozen[split] if lookup[split,q,k]['enabled']==enabled)[:2]
                for q,k in choices:
                    r=src[q];stream=(adapted[seed][split] if enabled else frozen[split])[q,k]
                    live.append(dict(head=name,expert=seed,split=split,field=k,enabled=enabled,expected_utility=lookup[split,q,k]['expected_utility'],
                        expected_text=stream['text'],row=dict(query_id=q,family_id=r['family_id'],tool=r['tool'],query=r['query'],arguments={}),
                        max_tokens=512 if split=='NATIVE' else 128))
            for plan in (('predicted','oracle') if split=='NATIVE' else ('target',)):
                counts=Counter();field_counts=Counter();changes=[];strata=defaultdict(Counter);pair=defaultdict(list)
                for r in rows:
                    q=r['query_id'];keys=plans[q,plan] if split=='NATIVE' else list(r['arguments']);values={p:{} for p in ('utility','demand','adapted','shared','oracle')}
                    for field in keys:
                        en=lookup[split,q,field]['enabled'];dn=demand[h['seed']][split,q,field]
                        b=frozen[split][q,field]['text'];v=adapted[seed][split][q,field]['text'];gold={field:r['arguments'][field]} if field in r['arguments'] else {}
                        bok=ok({field:b},gold);aok=ok({field:v},gold)
                        values['utility'][field]=v if en else b;values['demand'][field]=v if dn else b
                        values['adapted'][field]=v;values['shared'][field]=b;values['oracle'][field]=v if aok and not bok else b
                        counts.update(activated=en,generated_fields=1,input_tokens=frozen[split][q,field]['input_tokens'])
                        if field in r['arguments']:
                            uok=aok if en else bok;dok=aok if dn else bok
                            field_counts.update(n=1,utility_correct=uok,demand_correct=dok,adapted_correct=aok,shared_correct=bok,
                                fixes=uok and not bok,harms=bok and not uok)
                            if uok!=bok:changes.append(dict(query_id=q,field=field,fix=uok,before=b,after=values['utility'][field]))
                    oks={p:ok(v,r['arguments']) for p,v in values.items()};counts.update(n=1,**{p+'_correct':v for p,v in oks.items()})
                    output.write(json.dumps(dict(head=name,split=split,plan=plan,query_id=q,field_outputs=values['utility'],correct=oks),ensure_ascii=False)+'\n')
                    if split=='FRESH':
                        for key in (('positive' if r['positive'] else 'negative'),('distractor' if r['distractor'] else 'direct'),r['profile']):strata[key].update(n=1,**{p+'_correct':v for p,v in oks.items()})
                        pair[r['pair_id']].append(oks)
                if split=='NATIVE' and plan=='predicted':assert counts['oracle_correct']<=57
                key=split+'/'+plan;item=dict(counts=dict(counts),field_counts=dict(field_counts),field_changes=changes,strata=dict(strata))
                if split=='FRESH':item['pair_both_correct']={p:sum(all(row[p] for row in vs) for vs in pair.values()) for p in values}
                summaries[key]=item
                lines.append(f'|{seed}/{h["seed"]}|{h["counts"]["CALIB"]["correct"]}|{key}|'+
                    '|'.join(str(counts[p+'_correct']) for p in ('utility','demand','adapted','shared','oracle'))+f'|{counts["activated"]}/{counts["generated_fields"]}|')
        report[name]=summaries
lines+=['','FIELD级损害、fresh正负/干扰/成对结果见ANALYSIS.json。CALIB既用于早期专家选择也用于本轮头/阈值选择，以上均为开发证据，不能作独立确认。',
    '效用分类头9219参数，但需额外冻结3B前向提取每字段上下文，成本沿用R26/R27 FEATURES记录；真实策略全文验收另存LIVE结果。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'LIVE_REQUESTS.json').write_text(json.dumps(dict(models=models,heads=fit['heads'],checks=live),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
