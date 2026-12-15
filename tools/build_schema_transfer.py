"""Fresh executable operation requests on manually reviewed native DEV schemas."""
from collections import Counter
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];inventory=ROOT/'data/NATIVE_SCHEMA_INVENTORY'
source=json.loads((inventory/'SELECTED_SCHEMAS.json').read_text(encoding='utf-8'));schemas={r['family_id']:r for r in source}
out=ROOT/'data/SCHEMA_TRANSFER_V1';assert not out.exists()
old_numbers=set();old_dates=set();old_words=set()
for split in ('TRAIN','CALIB','DEV'):
    for row in map(json.loads,(ROOT/'data/CONTROLLED_OPS_V1'/(split+'.jsonl')).read_text(encoding='utf-8').splitlines()):
        op,v=row['operation'],row['operands']
        if op in ('copy_number','add','subtract','percent'):old_numbers.add(int(v['a']))
        if op in ('add','subtract'):old_numbers.add(int(v['b']))
        if op=='date_iso':old_dates.add(next(iter(row['arguments'].values())))
        if op=='lowercase':old_words.add(v['word'].lower())
numbers=[(13,3),(24,7),(31,9),(42,12)];assert not {x for p in numbers for x in p}&old_numbers
date_candidates=['March 17, 2022','June 14, 2023','September 19, 2021','November 23, 2020','April 12, 2024','May 26, 2022']
dates=[s for s in date_candidates if datetime.strptime(s,'%B %d, %Y').date().isoformat() not in old_dates][:4];assert len(dates)==4
words=['JuNgLe JaZz','MoUnTaIn CaFe','ClImAtE RePoRt','WiLdLiFe DoCuMeNtArY'];assert not {x.lower() for x in words}&old_words
counts={'engines':'limit','fetch_by_type_and_region':'limit','get_all_advisories':'limit','getrandomword':'count'}
date_fields={'birthday':'date','get_draw_result':'date','results_by_date':'date','v1_covid19':'date'}
text_fields={'get_channels':'keyword','keyword_search_at_coordinate_point':'query','retrieve_data':'search','video_search':'query'}
records=[]
def add(family,field,op,i,query,value,operands):
    schema=schemas[family];spec=schema['tool']['parameters'][field];kind=spec['type'].split(',')[0].strip()
    assert kind in ('int','float','str')
    if op in ('copy_number','add','subtract'):assert kind=='int' and isinstance(value,int) and 0<value<=54
    elif op=='percent':assert kind=='float' and 0<value<1
    else:assert kind=='str' and not spec.get('enum')
    records.append(dict(query_id='schema_transfer_v1_'+family+'_'+op+'_'+str(i),family_id=family,
        group_id='schema_transfer_input_'+op+'_'+str(i),split='DEV_SCHEMA_TRANSFER',target_field=field,
        operation=op,operands=operands,tool=schema['tool'],query=query,arguments={field:value},schema_sha256=schema['schema_sha256'],
        scope='Target parameter value only; other parameters are not evaluated or supplied'))
for family,field in counts.items():
    for i,(a,b) in enumerate(numbers):
        add(family,field,'copy_number',i,f'Set {field} to exactly {a}.',a,dict(a=a))
        add(family,field,'add',i,f'The requested number is the total of {a} items and {b} additional items. Set {field} to that total.',a+b,dict(a=a,b=b))
        add(family,field,'subtract',i,f'Start with {a} items and exclude {b} of them. Set {field} to the number remaining.',a-b,dict(a=a,b=b))
for family,field in date_fields.items():
    for i,text in enumerate(dates):add(family,field,'date_iso',i,f'Set {field} to the date {text}, written as YYYY-MM-DD.',
                                    datetime.strptime(text,'%B %d, %Y').date().isoformat(),dict(date_text=text))
for family,field in text_fields.items():
    for i,text in enumerate(words):add(family,field,'lowercase',i,f'Use the search phrase {json.dumps(text)}. Set {field} to that phrase with every ASCII letter converted to lowercase; preserve spaces.',
                                     text.lower(),dict(word=text))
for i,(a,_) in enumerate(numbers):
    add('bacterial_growth','time','percent',i,f'The elapsed time is {a}% of one minute. Use minutes as the time unit and set time to that duration as a numeric decimal.',
        float(Decimal(a)/Decimal(100)),dict(a=a))
assert len(records)==84 and len({r['query_id'] for r in records})==84
# Independent answer checks use distinct arithmetic and parsing paths.
for r in records:
    op,v=r['operation'],r['operands'];value=r['arguments'][r['target_field']]
    if op=='copy_number':assert value==v['a']
    elif op=='add':assert Decimal(str(value))==sum(map(Decimal,(v['a'],v['b'])))
    elif op=='subtract':assert Decimal(str(value))+Decimal(v['b'])==Decimal(v['a'])
    elif op=='percent':assert Decimal(str(value))*100==Decimal(v['a'])
    elif op=='date_iso':assert datetime.fromisoformat(value).strftime('%B %d, %Y').replace(' 0',' ')==v['date_text']
    else:assert value==''.join(chr(ord(c)+32) if 'A'<=c<='Z' else c for c in v['word'])
    assert hashlib.sha256(json.dumps(r['tool'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()==r['schema_sha256']
excluded=set(json.loads((inventory/'MANIFEST.json').read_text())['excluded_families'])
assert not {r['family_id'] for r in records}&excluded
out.mkdir();path=out/'DEV_SCHEMA_TRANSFER.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
manifest=dict(version='schema_transfer_v1',n=84,n_families=13,n_input_groups=24,
              operations=dict(Counter(r['operation'] for r in records)),sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()},
              selected_schemas_sha256=hashlib.sha256((inventory/'SELECTED_SCHEMAS.json').read_bytes()).hexdigest(),
              source_dev_sha256=json.loads((inventory/'SCHEMAS.json').read_text(encoding='utf-8'))['source_sha256'],
              validation='Independent arithmetic/date/case checks; no operand/date/word overlap with controlled TRAIN/CALIB/DEV; excludes all old native panel families',
              scope='Synthetic explicit requests on real schema metadata; target-only conditional generation, not natural full-call/API success',
              dependencies='Four numeric schemas share four input tuples across copy/add/subtract; date/text each four schemas share four inputs; percent one family only')
(out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
review=['# 全量请求与金标核读','','真实schema来自冻结清单；其余字段仅作上下文，未声称完整API调用合法。','']
for r in records:review.append(f'- `{r["query_id"]}`: {r["query"]} → `{json.dumps(r["arguments"],ensure_ascii=False)}`')
(out/'REVIEW.md').write_text('\n'.join(review)+'\n',encoding='utf-8');print(json.dumps(manifest,indent=2))
