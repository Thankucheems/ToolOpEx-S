"""Strict and fixed extraction readout of the frozen R29 model/interface matrix."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.field_local_probe import assemble
from opex.base_chat_probe import extracted_assembly
from opex.scoring import equal

NAME='R29_BASE_CHAT_20261208';root=ROOT/'output'/NAME;run=root/'recovered'/NAME
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def rec(name):return ROOT/'output'/name/'recovered'/name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

sources={k:read(ROOT/'data'/d/f) for k,d,f in [('fresh','FRESH_DEMAND_V1','DEV_FRESH.jsonl'),('schema','SCHEMA_TRANSFER_V1','DEV_SCHEMA_TRANSFER.jsonl'),
    ('native','NATIVE_DEV_PANEL64','SOURCE.jsonl'),('composition','CONTROLLED_COMPOSITION_V1','DEV_COMPOSITION.jsonl'),('binding','CONTROLLED_BINDING_V1','DEV_BINDING.jsonl')]}
controls={};fields={};provenance={}
for kind,folder in [('fresh',rec('R27_FRESH_DEMAND_20261208')/'pair_semantic_20261208'),
    ('schema',rec('R23_SCHEMA_TRANSFER_20261208')/'pair_semantic_20261208'),
    ('native',rec('R24_NATIVE_MATCHED_20261208')/'legacy_replay'),
    ('composition',rec('R20_INTERFACE_READOUT_20261208')/'target_single_semantic_20261208/local_composition'),
    ('binding',rec('R20_INTERFACE_READOUT_20261208')/'target_single_semantic_20261208/local_binding')]:
    rows=read(folder/'PREDICTIONS.jsonl');provenance[kind]={'predictions':sha(folder/'PREDICTIONS.jsonl')}
    controls[kind]={(r['query_id'],r.get('plan','target')):r for r in rows if r['mode']=='no_prefix'}
    if kind in ('fresh','schema'):
        target={r['query_id']:r['target_field'] for r in sources[kind]}
        fields[kind]={(r['query_id'],target[r['query_id']]):r['stream'] for r in rows if r['mode']=='no_prefix'}
    else:
        fields[kind]={(r['query_id'],r['field']):r['stream'] for r in read(folder/'FIELDS.jsonl') if r['mode']=='no_prefix'}
        provenance[kind]['fields']=sha(folder/'FIELDS.jsonl')

report={'provenance':provenance,'panels':{}}
lines=['# 原始3B、旧LoRA与聊天模板对照','','全部无前缀、无copy mixture。lora_raw复用旧缓存，其余使用官方多EOS停止集合；结束token另报，不能忽略这个解码边界差异。',
    '裸模型关闭全部LoRA B后与安装模块前首提示next-token logits完全相同；各面板8条旧无前缀全文重放。',
    '','|面板/计划|模式|严格正确|提取后正确|可严格组装|截断字段|输入token倍率|','|---|---|---:|---:|---:|---:|---:|']
fresh_lines=['','## 新需求面板','','|模式|严格正例/96|严格负例/96|严格成对/96|提取正例/96|提取负例/96|提取成对/96|','|---|---:|---:|---:|---:|---:|---:|']
for kind,source in sources.items():
    folder=run/kind;loaded=jr(folder/'LOADED.json');check=jr(folder/'BARE_MODEL_CHECK.json');replay=jr(folder/'REPLAY_CHECK.json')
    assert loaded['trainable_parameters']==0 and loaded['base_checkpoint_sha256']=='988f79e09cca9425e663ba686bc028b74fef21df834a84b3abbb1de93dc868ae'
    assert check['exact_logits'] and check['max_abs']==0 and check['lora_modules']==56
    assert len(replay)==8 and all(r['exact_text'] for r in replay)
    src={r['query_id']:r for r in source};rows=read(folder/'PREDICTIONS.jsonl');idx={(r['query_id'],r['plan'],r['mode']):r for r in rows}
    assert len(idx)==len(rows)==len(source)*3*(2 if kind=='native' else 1)
    mode_fields={(r['query_id'],r['field'],r['mode']):r for r in read(folder/'FIELDS.jsonl')}
    summaries={}
    for plan in (('predicted','oracle') if kind=='native' else ('target',)):
        for mode in ('lora_raw','bare_raw','bare_chat','lora_chat'):
            counts=Counter();strata=defaultdict(Counter);pairs=defaultdict(list);diff={'fixes':[],'harms':[]};field_counts=Counter();field_changes=[];stops=Counter()
            for q,r in src.items():
                old=controls[kind][q,plan];keys=old['plan_keys'] if kind=='native' else list(r['arguments'])
                oldstreams={k:fields[kind][q,k] for k in keys};before={k:s['text'] for k,s in oldstreams.items()}
                bv,_=assemble(before);bok=bv is not None and equal(bv,r['arguments'])
                if mode=='lora_raw':streams=oldstreams;outputs=before
                else:
                    current=idx[q,plan,mode];assert current['plan_keys']==keys
                    streams={k:mode_fields[q,k,mode]['stream'] for k in keys};outputs={k:s['text'] for k,s in streams.items()}
                    assert outputs==current['field_outputs']
                av,_=assemble(outputs);ev,_=extracted_assembly(outputs)
                ok=av is not None and equal(av,r['arguments']);eok=ev is not None and equal(ev,r['arguments'])
                if mode!='lora_raw':
                    assert ok==current['result']['raw_typed_exact'] and eok==current['extraction_result']['raw_typed_exact']
                counts.update(n=1,correct=ok,extraction_correct=eok,baseline=bok,valid=av is not None,
                    caps=sum(not s['terminated'] for s in streams.values()),input_tokens=sum(s['input_tokens'] for s in streams.values()),
                    output_tokens=sum(s['output_tokens'] for s in streams.values()),baseline_input_tokens=sum(s['input_tokens'] for s in oldstreams.values()))
                if ok and not bok:diff['fixes'].append(q)
                if bok and not ok:diff['harms'].append(q)
                for field in keys:
                    s=streams[field];stops[str(s.get('stop_token_id','legacy_eos' if s['terminated'] else None))]+=1
                    if field not in r['arguments']:continue
                    a,_=assemble({field:outputs[field]});b,_=assemble({field:before[field]});e,_=extracted_assembly({field:outputs[field]})
                    aok=a is not None and equal(a[field],r['arguments'][field]);b_ok=b is not None and equal(b[field],r['arguments'][field]);e_ok=e is not None and equal(e[field],r['arguments'][field])
                    field_counts.update(n=1,correct=aok,extraction_correct=e_ok,baseline_correct=b_ok,fixes=aok and not b_ok,harms=b_ok and not aok)
                    if aok!=b_ok or e_ok!=aok:field_changes.append(dict(query_id=q,field=field,strict_correct=aok,extraction_correct=e_ok,baseline_correct=b_ok,before=before[field],after=outputs[field]))
                if kind=='fresh':
                    for key in (('positive' if r['positive'] else 'negative'),('distractor' if r['distractor'] else 'direct'),r['profile']):strata[key].update(n=1,correct=ok,extraction_correct=eok)
                    pairs[r['pair_id']].append((bool(ok),bool(eok)))
            if kind=='native' and plan=='predicted':assert counts['correct']<=57 and counts['extraction_correct']<=57
            item=dict(counts=dict(counts),strata=dict(strata),paired_vs_lora_raw=diff,field_counts=dict(field_counts),field_changes=field_changes,stop_tokens=dict(stops),input_token_ratio=counts['input_tokens']/counts['baseline_input_tokens'])
            if kind=='fresh':
                assert len(pairs)==96 and all(len(v)==2 for v in pairs.values());item['pair_both_correct']=sum(all(x[0] for x in v) for v in pairs.values());item['extraction_pair_both_correct']=sum(all(x[1] for x in v) for v in pairs.values())
                fresh_lines.append(f'|{mode}|{strata["positive"]["correct"]}|{strata["negative"]["correct"]}|{item["pair_both_correct"]}|{strata["positive"]["extraction_correct"]}|{strata["negative"]["extraction_correct"]}|{item["extraction_pair_both_correct"]}|')
            summaries[plan+'/'+mode]=item
            lines.append(f'|{kind}/{plan}|{mode}|{counts["correct"]}/{counts["n"]}|{counts["extraction_correct"]}|{counts["valid"]}|{counts["caps"]}|{item["input_token_ratio"]:.3f}|')
    report['panels'][kind]=dict(results=summaries,readout=jr(folder/'READOUT.json'),loaded=loaded,bare_check=check)
lines+=fresh_lines+['','native固定旧预测键计划是值生成对照，不代表裸模型端到端系统；Oracle仅诊断。严格与固定提取分数分开报告，字段变化、停止token和成本见ANALYSIS.json。所有结果为开发证据。','']
(root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
