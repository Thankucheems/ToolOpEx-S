from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.field_local_probe import assemble
from opex.scoring import equal

NAME='R28_TEXT_BASELINE_20261208';root=ROOT/'output'/NAME;run=root/'recovered'/NAME
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def rec(name):return ROOT/'output'/name/'recovered'/name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

sources={k:read(ROOT/'data'/d/f) for k,d,f in [('fresh','FRESH_DEMAND_V1','DEV_FRESH.jsonl'),('schema','SCHEMA_TRANSFER_V1','DEV_SCHEMA_TRANSFER.jsonl'),
    ('native','NATIVE_DEV_PANEL64','SOURCE.jsonl'),('composition','CONTROLLED_COMPOSITION_V1','DEV_COMPOSITION.jsonl'),('binding','CONTROLLED_BINDING_V1','DEV_BINDING.jsonl')]}
controls={};fields={}
for kind,folder,mode in [('fresh',rec('R27_FRESH_DEMAND_20261208')/'pair_semantic_20261208','shared'),
    ('schema',rec('R23_SCHEMA_TRANSFER_20261208')/'pair_semantic_20261208','shared'),
    ('native',rec('R24_NATIVE_MATCHED_20261208')/'legacy_replay','shared'),
    ('composition',rec('R20_INTERFACE_READOUT_20261208')/'target_single_semantic_20261208/local_composition','target_shared'),
    ('binding',rec('R20_INTERFACE_READOUT_20261208')/'target_single_semantic_20261208/local_binding','target_shared')]:
    rows=read(folder/'PREDICTIONS.jsonl')
    controls[kind]={(r['query_id'],r.get('plan','target')):r for r in rows if r['mode']==mode}
    if kind in ('fresh','schema'):
        target={r['query_id']:r['target_field'] for r in sources[kind]}
        fields[kind]={(r['query_id'],target[r['query_id']]):r['stream'] for r in rows if r['mode']==mode}
    else:fields[kind]={(r['query_id'],r['field']):r['stream'] for r in read(folder/'FIELDS.jsonl') if r['mode']==mode}

report={};lines=['# 固定自然语言提示强基线','','两版事先固定措辞×有无共享目标前缀；无新训练或专家残差。各面板8个旧共享字段全文重放。',
    '这是见到R27之后提出的开发对照，没有挑最佳提示替代全部结果。',
    '','|面板/计划|模式|正确|原共享|有效JSON|截断字段|对共享修复/损害|输入token倍率|','|---|---|---:|---:|---:|---:|---:|---:|']
fresh_lines=['','## R27正负分层','','|模式|正例/96|负例/96|双题均对/96|直接/96|干扰/96|','|---|---:|---:|---:|---:|---:|']
for kind,source in sources.items():
    folder=run/kind;loaded=jr(folder/'LOADED.json');assert loaded['trainable_parameters']==0 and loaded['base_sha256']=='988f79e09cca9425e663ba686bc028b74fef21df834a84b3abbb1de93dc868ae'
    replay=jr(folder/'REPLAY_CHECK.json');assert len(replay)==8 and all(r['exact_text'] for r in replay)
    src={r['query_id']:r for r in source};rows=read(folder/'PREDICTIONS.jsonl');idx={(r['query_id'],r['plan'],r['mode']):r for r in rows}
    assert len(idx)==len(rows)==len(source)*4*(2 if kind=='native' else 1)
    mode_fields={(r['query_id'],r['field'],r['mode']):r for r in read(folder/'FIELDS.jsonl')}
    summaries={}
    for plan in (('predicted','oracle') if kind=='native' else ('target',)):
        for mode in ('generic_shared','generic_none','typed_shared','typed_none'):
            counts=Counter();strata=defaultdict(Counter);pairs=defaultdict(list);diff=dict(fixes=[],harms=[]);field_counts=Counter();field_changes=[]
            for q,r in src.items():
                current=idx[q,plan,mode];old=controls[kind][q,plan];s=current['result'];base=old['result'];ok=s['raw_typed_exact'];bok=base['raw_typed_exact']
                counts.update(n=1,correct=ok,baseline=bok,valid=s['valid'],caps=current['caps'],input_tokens=current['input_tokens'],output_tokens=current['output_tokens'])
                if ok and not bok:diff['fixes'].append(q)
                if bok and not ok:diff['harms'].append(q)
                keys=current['plan_keys'];expected=old['plan_keys'] if kind=='native' else list(r['arguments']);assert keys==expected
                for field in keys:
                    previous=fields[kind][q,field];counts['baseline_input_tokens']+=previous['input_tokens']
                    if field not in r['arguments']:continue
                    before=previous['text'];after=current['field_outputs'][field]
                    assert after==mode_fields[q,field,mode]['stream']['text']
                    av,_=assemble({field:after});bv,_=assemble({field:before});aok=av is not None and equal(av[field],r['arguments'][field]);b_ok=bv is not None and equal(bv[field],r['arguments'][field])
                    field_counts.update(n=1,correct=aok,baseline_correct=b_ok,fixes=aok and not b_ok,harms=b_ok and not aok)
                    if aok!=b_ok:field_changes.append(dict(query_id=q,field=field,fix=bool(aok),before=before,after=after))
                if kind=='fresh':
                    for key in (('positive' if r['positive'] else 'negative'),('distractor' if r['distractor'] else 'direct'),r['profile']):strata[key].update(n=1,correct=ok)
                    pairs[r['pair_id']].append(bool(ok))
            if kind=='native' and plan=='predicted':assert counts['correct']<=57
            item=dict(counts=dict(counts),strata=dict(strata),paired_vs_shared=diff,field_counts=dict(field_counts),field_changes=field_changes,
                      input_token_ratio=counts['input_tokens']/counts['baseline_input_tokens'])
            if kind=='fresh':
                assert len(pairs)==96 and all(len(v)==2 for v in pairs.values());item['pair_both_correct']=sum(all(v) for v in pairs.values())
                fresh_lines.append(f'|{mode}|{strata["positive"]["correct"]}|{strata["negative"]["correct"]}|{item["pair_both_correct"]}|{strata["direct"]["correct"]}|{strata["distractor"]["correct"]}|')
            summaries[plan+'/'+mode]=item
            lines.append(f'|{kind}/{plan}|{mode}|{counts["correct"]}/{counts["n"]}|{counts["baseline"]}|{counts["valid"]}|{counts["caps"]}|{len(diff["fixes"])}/{len(diff["harms"])}|{item["input_token_ratio"]:.3f}|')
    report[kind]=summaries
lines+=fresh_lines+['','字段级损害（包括原先已错调用中的新增错误）、逐题变化及token总数见ANALYSIS.json。Oracle键计划不作部署成绩；多个生成调用/额外输入token的成本不能省略。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
