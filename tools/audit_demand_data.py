from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];out=ROOT/'data/DEMAND_SCOPE_V1R1'
manifest=json.loads((out/'MANIFEST.json').read_text());report={};groups={}
for split in ('TRAIN','CALIB','DEV'):
    path=out/(split+'.jsonl');assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['sha256'][path.name]
    rows=list(map(json.loads,path.read_text(encoding='utf-8').splitlines()))
    source={r['query_id']:r for r in map(json.loads,(ROOT/'data/CONTROLLED_OPS_V1'/(split+'.jsonl')).read_text(encoding='utf-8').splitlines())}
    counts=Counter();positions=Counter();groups[split]={g for r in rows for g in r['source_group_ids']}
    for r in rows:
        assert r['tool']['name'].startswith('tool_') and all(k.startswith('arg_') for k in r['tool']['parameters'])
        field=r['target_field'];answer=r['arguments'][field];kind=r['demand_subtype'];positions[list(r['tool']['parameters']).index(field)]+=1
        if kind in ('text','api_numeric'):
            original=source[r['source_query_id']];assert original['operands']==r['operands']
            if kind=='text':assert answer==r['operands']['word'] and json.dumps(answer) in r['query']
            else:
                desc=r['tool']['parameters'][field]['description'];assert desc.startswith(('The first','The second'))
                operand='a' if desc.startswith('The first') else 'b';assert Decimal(str(answer))==Decimal(r['operands'][operand])
            assert r['demand_class']==0
        else:
            original=source[r['query_id']];assert answer==next(iter(original['arguments'].values())) and r['operation']==original['operation']
            assert r['demand_class']==(0 if kind=='copy_number' else 1 if kind in ('add','subtract','percent') else 2)
        counts[kind]+=1
    assert positions[0]==positions[1]
    report[split]=dict(rows=len(rows),subtypes=dict(counts),positions=dict(positions),groups=len(groups[split]))
assert all(not groups[a]&groups[b] for a,b in [('TRAIN','CALIB'),('TRAIN','DEV'),('CALIB','DEV')])
report['review']='All generation templates and representative first/second-operand, target-position and string-preservation examples read; exact program checks cover every derived answer. Preliminary DEMAND_SCOPE_V1 never deployed or inferred; revision1 removes name-style class cues.'
(out/'AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report))
