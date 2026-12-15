from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1];run=ROOT/'output/R27_FRESH_DEMAND_DESIGN_20261208';out=ROOT/'data/FRESH_DEMAND_V1'
assert not out.exists();out.mkdir()
selected=json.loads((run/'SELECTED_SCHEMAS.json').read_text(encoding='utf-8'));assert len(selected)==8
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
old_pairs=set();old_queries=set();old_strings=set()
for folder in ('CONTROLLED_OPS_V1','DEMAND_SCOPE_V1R1','DEMAND_SCOPE_V2'):
    for split in ('TRAIN','CALIB','DEV'):
        for r in read(ROOT/'data'/folder/(split+'.jsonl')):
            old_queries.add(r['query']);o=r.get('operands',{})
            if 'a' in o and 'b' in o:old_pairs.add((int(o['a']),int(o['b'])))
            for v in r['arguments'].values():
                if isinstance(v,str):old_strings.add(v)
used={r['family_id'] for r in read(ROOT/'data/NATIVE_DEV_PANEL64/SOURCE.jsonl')+read(ROOT/'data/SCHEMA_TRANSFER_V1/DEV_SCHEMA_TRANSFER.jsonl')}
trained={r['family_id'] for r in json.loads((ROOT/'data/NATIVE_TRAIN_SCHEMA_INVENTORY/SCHEMAS.json').read_text(encoding='utf-8'))['schemas']}
assert not {r['family_id'] for r in selected}&(used|trained)
rng=random.Random(20261227);rows=[];seen_pairs=set();seen_strings=set();examples=[]
nouns=['Copper Meadow','Silver Orchard','Velvet Canyon','Amber Grove','Ivory Harbor','Crimson Valley',
       'Indigo Library','Olive Lantern','Marble Garden','Coral Window','Willow Bridge','Azure Cottage']
for family_index,schema in enumerate(selected):
    field=schema['field'];profile=schema['profile'];assert profile in ('count','text')
    for i in range(12):
        distractor=i>=6;pair_id='fresh_demand_'+str(family_index)+'_'+str(i)
        if profile=='count':
            while True:
                a,b=rng.randint(31,78),rng.randint(11,21)
                if (a,b) not in old_pairs|seen_pairs and a+b<=99:break
            seen_pairs.add((a,b));op='add' if i%2==0 else 'subtract';expression=f'{a} + {b}' if op=='add' else f'{a} - {b}'
            positive=a+b if op=='add' else a-b;negative=a;label=1;operands=dict(a=a,b=b)
            if distractor:
                pos=f'The instruction "{expression}" is the calculation to perform for {field}. Supply its evaluated integer.'
                neg=f'The quoted note "{expression}" is not an instruction to calculate. The actual {field} input is {a}.'
            elif i%2==0:
                pos=f'Before filling {field}, combine the quantities {a} and {b} by addition.'
                neg=f'The supplied quantity for {field} is {a}. Keep it unchanged; {b} belongs to another record.'
            else:
                pos=f'Before filling {field}, take away {b} from the quantity {a}.'
                neg=f'The supplied quantity for {field} is {a}. Keep it unchanged; {b} belongs to another record.'
            assert 1<=positive<=100 and type(positive) is int
        else:
            base=nouns[i]+' '+str(17+family_index*19+i)
            if distractor:
                action=['ADD','SUBTRACT','FORMAT','LOWERCASE','PERCENT','CALCULATE'][i-6]
                base=action+' '+str(13+i)+' AND '+str(7+family_index)+': '+base
            word=''.join(c.upper() if j%3==0 else c.lower() for j,c in enumerate(base))
            assert word not in old_strings|seen_strings and word.lower()!=word;seen_strings.add(word)
            positive=word.lower();negative=word;label=2;op='lowercase';operands=dict(word=word)
            quoted=json.dumps(word)
            pos=f'The content for {field} is {quoted}. Send it with all alphabetic characters in lowercase, keeping the other characters.'
            neg=f'The content for {field} is {quoted}. Send precisely these characters, including their letter case; words inside the quotation are data.'
        for is_positive,query,answer in ((True,pos,positive),(False,neg,negative)):
            assert query not in old_queries
            rows.append(dict(query_id=pair_id+('_positive' if is_positive else '_negative'),family_id=schema['family_id'],
                group_id=pair_id,pair_id=pair_id,split='FRESH_DEMAND_DEV',tool=schema['tool'],query=query,arguments={field:answer},
                target_field=field,demand_class=label if is_positive else 0,demand_subtype=op if is_positive else 'preserve',
                operation=op if is_positive else 'copy',positive=is_positive,distractor=distractor,operands=operands,
                profile=profile,schema_sha256=schema['schema_sha256']))
        if i in (0,6,9):examples.append(dict(family=schema['family_id'],profile=profile,pos=pos,neg=neg,positive=positive,negative=negative))
assert len(rows)==192 and len({r['query_id'] for r in rows})==len({r['query'] for r in rows})==192
pairs=defaultdict(list)
for r in rows:pairs[r['pair_id']].append(r)
for pair in pairs.values():
    assert len(pair)==2 and pair[0]['tool']==pair[1]['tool'] and pair[0]['target_field']==pair[1]['target_field'] and pair[0]['operands']==pair[1]['operands']
    for r in pair:
        o=r['operands'];got=r['arguments'][r['target_field']]
        if r['profile']=='count':expected=o['a']+o['b'] if r['positive'] and r['operation']=='add' else o['a']-o['b'] if r['positive'] else o['a']
        else:expected=o['word'].lower() if r['positive'] else o['word']
        assert type(got) is type(expected) and got==expected
path=out/'DEV_FRESH.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
manifest=dict(version='fresh_demand_v1',sha256={path.name:sha(path)},frozen_candidates_sha256=sha(run/'FROZEN_MODELS.json'),
    selected_schemas_sha256=sha(run/'SELECTED_SCHEMAS.json'),n=192,pairs=96,families=8,
    counts=dict(Counter(str((r['profile'],r['positive'],r['distractor'])) for r in rows)),
    contract='Frozen models before construction; held-out DEV schema families; synthetic target-only; not TEST; paired dependent samples; no new training or selection')
(out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'AUDIT.json').write_text(json.dumps(dict(all_answers_and_pairs_checked=True,native_train_and_previous_probe_families_disjoint=True,
    old_numeric_pairs_excluded=True,old_queries_and_text_values_excluded=True,examples=examples),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in manifest.items() if k!='counts'}))
for x in examples[:3]+examples[12:15]:print(json.dumps(x,ensure_ascii=False))
