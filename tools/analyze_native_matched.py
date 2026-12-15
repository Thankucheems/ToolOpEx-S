from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R24_NATIVE_MATCHED_20261208';root=ROOT/'output'/NAME
folder=root/'recovered'/NAME
def read(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
old=ROOT/'output/R18_NATIVE_FIELD_PLAN_20261208/recovered/R18_NATIVE_FIELD_PLAN_20261208/native'
anchor=folder/'legacy_replay'
legacy=read(anchor/'PREDICTIONS.jsonl');baseline={(r['query_id'],r['plan'],r['mode']):r for r in legacy}
assert len(baseline)==len(legacy)==384
for r in read(old/'PREDICTIONS.jsonl'):
    new=baseline[r['query_id'],r['plan'],r['mode']]
    assert all(new[k]==r[k] for k in ('text','field_outputs','plan_keys','result','caps','assembly_errors'))
old_fields=read(old/'FIELDS.jsonl');new_fields=read(anchor/'FIELDS.jsonl')
field_index={(r['query_id'],r['field'],r['mode']):r for r in new_fields}
assert len(field_index)==len(new_fields)==len(old_fields)
for r in old_fields:assert field_index[r['query_id'],r['field'],r['mode']]['stream']['text']==r['stream']['text']
plan=json.loads((root/'PLAN.json').read_text());report={}
lines=['# 接口匹配模型的原生自然请求读出','','预测键计划来自冻结R13，57/64正确为严格成绩上限；Oracle只作诊断。九模型按此前CALIB选择，不按本面板挑选。',
       '',f'旧R18的384条组装记录与{len(old_fields)}条字段文本全部重放。',
       '','|模型|计划|严格/64|语义/64|P1语义/64|可组装/64|截断字段|对冻结共享修复/损害|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
for m in plan['models']:
    name='pair_'+m['group']+'_'+str(m['seed']);p=folder/name
    loaded=json.loads((p/'LOADED.json').read_text());assert loaded['experts_sha256']==m['sha256'] and loaded['base_sha256']==m['base_sha256']
    assert loaded['type_routing'] and loaded['trainable_parameters']==0
    rows=read(p/'PREDICTIONS.jsonl');idx={(r['query_id'],r['plan']):r for r in rows};assert len(idx)==len(rows)==128
    summary={}
    for kind in ('predicted','oracle'):
        counts=Counter();pairs=dict(fixes=[],harms=[])
        for r in rows:
            if r['plan']!=kind:continue
            q=r['query_id'];s=r['result'];b=baseline[q,kind,'shared']['result']['raw_typed_exact']
            counts.update(n=1,raw=s['raw_typed_exact'],semantic=s['raw_semantic'],p1_semantic=s['p1_semantic'],valid=s['valid'],caps=r['caps'])
            other=idx[q,'oracle' if kind=='predicted' else 'predicted']
            for field in r['field_outputs'].keys()&other['field_outputs'].keys():assert r['field_outputs'][field]==other['field_outputs'][field]
            assert r['plan_keys']==baseline[q,kind,'shared']['plan_keys']
            if s['raw_typed_exact'] and not b:pairs['fixes'].append(q)
            if b and not s['raw_typed_exact']:pairs['harms'].append(q)
        assert counts['n']==64
        if kind=='predicted':assert counts['raw']<=57
        summary[kind]=dict(counts=dict(counts),paired_vs_shared=pairs)
        lines.append('|'+name+'|'+kind+'|'+'|'.join(str(counts[k]) for k in ('raw','semantic','p1_semantic','valid','caps'))+f'|{len(pairs["fixes"])}/{len(pairs["harms"])}|')
    fields=read(p/'FIELDS.jsonl');coverage=Counter();bank_counts=defaultdict(Counter);changes=[]
    assert {(r['query_id'],r['field']) for r in fields}=={(r['query_id'],r['field']) for r in old_fields}
    for r in fields:
        key=r['query_id'],r['field'],'shared';b=field_index[key];bank=r['bank'];coverage[bank]+=1
        if bank==-1:assert r['stream']['text']==b['stream']['text'],'Frozen fallback changed!'
        if 'oracle' not in r['requested_by']:continue
        aok=r['result']['raw_typed_exact'];bok=b['result']['raw_typed_exact']
        bank_counts[bank].update(n=1,correct=aok,baseline=bok,fixes=aok and not bok,harms=bok and not aok)
        if aok!=bok:changes.append(dict(query_id=r['query_id'],field=r['field'],bank=bank,fix=bool(aok),before=b['stream']['text'],after=r['stream']['text']))
    summary['field_coverage']=dict(coverage);summary['gold_field_counts_by_bank']=dict(bank_counts);summary['field_changes']=changes
    report[name]=summary
lines+=['','冻结同接口共享：预测54/64、Oracle58/64；旧共享常量45/48。',
        '列表/布尔/元组等未训练类型统一冻结共享前缀fallback，字段全文必须重放；各模型适配覆盖相同。多次局部生成成本、重复开发面板、标签歧义限制不变。','']
(root/'ANALYSIS.json').write_text(json.dumps(dict(models=report,replayed_predictions=384,replayed_field_texts=len(old_fields)),ensure_ascii=False,indent=2),encoding='utf-8')
(root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
