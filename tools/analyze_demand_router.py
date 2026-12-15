"""Exact value-stream replay of a frozen input-only routing policy."""
from collections import Counter,defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex import scoring
from opex.field_local_probe import assemble
from opex.demand_router import compatible_bank

p=argparse.ArgumentParser();p.add_argument('--run',default='R25_DEMAND_ROUTER_20261208');args=p.parse_args()
NAME=args.run;root=ROOT/'output'/NAME;run=root/'recovered'/NAME/'routing'
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jread(p):return json.loads(p.read_text(encoding='utf-8'))
def recovered(name):return ROOT/'output'/name/'recovered'/name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def field_cache(path,mode):
    rows=[r for r in read(path) if r['mode']==mode]
    result={(r['query_id'],r['field']):r['stream'] for r in rows};assert len(result)==len(rows);return result

models=[m for m in jread(ROOT/'output/R21_INTERFACE_LR_20261208/SELECTION.json')['models'] if m['interface']=='target_pair']
fit=jread(run/'READOUT.json');loaded=jread(run/'LOADED.json');assert loaded['trainable_base_parameters']==0
records={s:read(ROOT/'data'/folder/file) for s,folder,file in [
    ('NATIVE','NATIVE_DEV_PANEL64','SOURCE.jsonl'),('SCHEMA','SCHEMA_TRANSFER_V1','DEV_SCHEMA_TRANSFER.jsonl'),
    ('COMPOSITION','CONTROLLED_COMPOSITION_V1','DEV_COMPOSITION.jsonl'),('BINDING','CONTROLLED_BINDING_V1','DEV_BINDING.jsonl')]}
for key,split,folder,file in [('schema_data','SCHEMA','SCHEMA_TRANSFER_V1','DEV_SCHEMA_TRANSFER.jsonl'),
    ('composition_data','COMPOSITION','CONTROLLED_COMPOSITION_V1','DEV_COMPOSITION.jsonl'),('binding_data','BINDING','CONTROLLED_BINDING_V1','DEV_BINDING.jsonl')]:
    assert loaded['sources'][key]==sha(ROOT/'data'/folder/file)
frozen={};adapted={};plans={}
native=recovered('R24_NATIVE_MATCHED_20261208');schema=recovered('R23_SCHEMA_TRANSFER_20261208')
frozen['NATIVE']=field_cache(native/'legacy_replay/FIELDS.jsonl','shared')
for r in read(native/'legacy_replay/PREDICTIONS.jsonl'):
    if r['mode']=='shared':plans[r['query_id'],r['plan']]=r['plan_keys']
anchor=read(schema/'pair_semantic_20261208/PREDICTIONS.jsonl')
target_by_q={r['query_id']:r['target_field'] for r in records['SCHEMA']}
frozen['SCHEMA']={(r['query_id'],target_by_q[r['query_id']]):r['stream'] for r in anchor if r['mode']=='shared'}
anchor_local=recovered('R20_INTERFACE_READOUT_20261208')/'target_single_semantic_20261208'
for split in ('COMPOSITION','BINDING'):frozen[split]=field_cache(anchor_local/('local_'+split.lower())/'FIELDS.jsonl','target_shared')
for m in models:
    name='pair_'+m['group']+'_'+str(m['seed']);adapted[name]={}
    for p in (native/name,schema/name):
        meta=jread(p/'LOADED.json');assert meta['experts_sha256']==m['sha256'] and meta['base_sha256']==loaded['base_sha256']==m['base_sha256']
    adapted[name]['NATIVE']=field_cache(native/name/'FIELDS.jsonl','adapted')
    mode='type_route' if m['group']=='semantic' else 'planned'
    adapted[name]['SCHEMA']={(r['query_id'],target_by_q[r['query_id']]):r['stream'] for r in read(schema/name/'PREDICTIONS.jsonl') if r['mode']==mode}
    source='R20_INTERFACE_READOUT_20261208' if m['parent']=='R19_INTERFACE_TRAIN_20261208' else 'R22_SELECTED_INTERFACE_READOUT_20261208'
    p=recovered(source)/m['arm'];meta=jread(p/'LOADED.json');assert meta['experts_sha256']==m['sha256']
    for split in ('COMPOSITION','BINDING'):
        prefix='type_route_' if m['group']=='semantic' else 'local_'
        adapted[name][split]=field_cache(p/(prefix+split.lower())/'FIELDS.jsonl','target_planned')
    for split in records:assert adapted[name][split].keys()==frozen[split].keys()

report={};class_lines=['# 需求路由分类与缓存执行回放','','所有头按独立CALIB macro-F1选epoch，三种子全部保留；下游九模型固定R21选择。',
    '无新值生成；每个字段按兼容路由选择已有类型适配文本或共享文本。分类0表示共享回退，未调用copy bank。',
    '',f'|路由头|epoch|CALIB正确/{loaded["manifest"]["counts"]["CALIB"]["n"]}|CALIB macro-F1|scope DEV正确/192|COMPOSITION分类/288|BINDING分类/288|SCHEMA分类/84|',
    '|---|---:|---:|---:|---:|---:|---:|---:|']
execution_file=root/'REPLAY_PREDICTIONS.jsonl'
with execution_file.open('w',encoding='utf-8') as output:
    for head in fit['heads']:
        head_name=head['kind']+'_'+str(head['seed']);scores=head['scores']
        class_lines.append(f'|{head_name}|{head["selected_epoch"]}|{scores["CALIB"]["correct"]}|{scores["CALIB"]["macro_f1"]:.4f}|'+
                           '|'.join(str(scores[s]['correct']) for s in ('DEV','COMPOSITION','BINDING','SCHEMA'))+'|')
        predictions=read(run/(head_name+'_PREDICTIONS.jsonl'));lookup={(r['split'],r['query_id'],r['field']):r for r in predictions};assert len(lookup)==len(predictions)
        result={}
        for m in models:
            model='pair_'+m['group']+'_'+str(m['seed']);summaries={}
            for split,rows in records.items():
                assert {(q,k) for s,q,k in lookup if s==split}==frozen[split].keys()
                for plan in (('predicted','oracle') if split=='NATIVE' else ('target',)):
                    counts=Counter();pairs=dict(fixes=[],harms=[]);activation=Counter()
                    for row in rows:
                        q=row['query_id'];keys=plans[q,plan] if split=='NATIVE' else list(row['arguments'])
                        outputs={};baseline={};caps=0
                        for field in keys:
                            policy=lookup[split,q,field];spec=row['tool']['parameters'][field]
                            assert policy['bank']==compatible_bank(policy['prediction'],spec)
                            active=policy['bank']>=0;activation['adapted' if active else 'shared']+=1
                            stream=(adapted[model][split] if active else frozen[split])[q,field]
                            outputs[field]=stream['text'];baseline[field]=frozen[split][q,field]['text'];caps+=not stream['terminated']
                        combined,errors=assemble(outputs);plain,_=assemble(baseline)
                        text=json.dumps(combined,ensure_ascii=False) if combined is not None else '<field_assembly_failed>'
                        plain_text=json.dumps(plain,ensure_ascii=False) if plain is not None else '<field_assembly_failed>'
                        params={k:row['tool']['parameters'][k] for k in keys} if split=='SCHEMA' else row['tool']['parameters']
                        value=scoring.evaluate(text,row['arguments'],params);base=scoring.evaluate(plain_text,row['arguments'],params)
                        counts.update(n=1,raw=value['raw_typed_exact'],baseline=base['raw_typed_exact'],valid=value['valid'],caps=caps)
                        if value['raw_typed_exact'] and not base['raw_typed_exact']:pairs['fixes'].append(q)
                        if base['raw_typed_exact'] and not value['raw_typed_exact']:pairs['harms'].append(q)
                        output.write(json.dumps(dict(head=head_name,model=model,split=split,plan=plan,query_id=q,field_outputs=outputs,
                            text=text,result=value,assembly_errors=errors,caps=caps),ensure_ascii=False)+'\n')
                    if split=='NATIVE' and plan=='predicted':assert counts['raw']<=57
                    summaries[split+'/'+plan]=dict(counts=dict(counts),activation=dict(activation),paired_vs_shared=pairs)
            result[model]=summaries
        report[head_name]=result

lines=class_lines
for split,plan in [('NATIVE','predicted'),('NATIVE','oracle'),('SCHEMA','target'),('COMPOSITION','target'),('BINDING','target')]:
    key=split+'/'+plan;lines+=['','## '+key,'','每格三个专家训练种子08/09/10；行是路由头训练种子，全部交叉保留。',
                             '','|路由头|semantic|shared|type|冻结共享|','|---|---:|---:|---:|---:|']
    for name,models_report in report.items():
        values=[]
        for group in ('semantic','shared','type'):
            values.append('/'.join(str(models_report['pair_'+group+'_'+str(seed)][key]['counts']['raw']) for seed in (20261208,20261209,20261210)))
        baseline=next(iter(models_report.values()))[key]['counts']['baseline']
        lines.append('|'+name+'|'+'|'.join(values)+'|'+str(baseline)+'|')
lines+=['','原生Oracle键、合成schema目标提供、重复开发面板和非独立样本限制不变。三次路由训练×三次专家训练不是九个独立数据样本。',
        '特征提取另需每目标一次3B上下文前向；FEATURES.json保留时间，不能仅按9219个头参数声称低部署成本。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(heads=fit['heads'],execution=report,features=jread(run/'FEATURES.json'),
    replay_sha256=sha(execution_file)),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
