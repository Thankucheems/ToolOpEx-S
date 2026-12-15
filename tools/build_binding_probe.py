"""DEV-only minimal pairs exchanging field roles with identical request token bags."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'data/CONTROLLED_OPS_V1/DEV.jsonl'
groups=defaultdict(dict)
for row in map(json.loads,source.read_text(encoding='utf-8').splitlines()):
    if row['operation'] in ('copy_number','add','subtract','percent'):
        groups[row['group_id']][row['operation']]=row
records=[]
for group,rows in groups.items():
    a=rows['copy_number']['operands']['a'];b=rows['copy_number']['operands']['b']
    phrases={'copy_number':f'the unchanged number {a}', 'add':f'the sum of {a} and {b}',
             'subtract':f'the result of subtracting {b} from {a}', 'percent':f'the decimal ratio equal to {a} percent'}
    for operation in ('add','subtract','percent'):
        pair=group+'_'+operation
        tool=dict(name='bind_'+hashlib.sha256(pair.encode()).hexdigest()[:8],
                  description='Record both requested numeric results in one call.',
                  parameters={field:dict(type='number',description='The requested numeric result.') for field in ('value_0','value_1')})
        expected={op:next(iter(rows[op]['arguments'].values())) for op in ('copy_number',operation)}
        # Non-degenerate counterfactual answers are mandatory.
        assert expected['copy_number']!=expected[operation]
        variants=[]
        for variant in (0,1):
            fields=['value_0','value_1'][::1 if variant==0 else -1]
            query=f"Set {fields[0]} to {phrases['copy_number']}. Set {fields[1]} to {phrases[operation]}."
            mapping=dict(zip(fields,('copy_number',operation)))
            row=dict(query_id='binding_v1_'+pair+'_'+str(variant),pair_id=pair,variant=variant,
                     family_id=rows['copy_number']['family_id'],group_id=group,split='DEV_BINDING',tool=tool,query=query,
                     arguments={f:expected[op] for f,op in mapping.items()},operations_by_field=mapping,
                     source_query_ids=[rows['copy_number']['query_id'],rows[operation]['query_id']])
            variants.append(row)
        assert Counter(variants[0]['query'].split())==Counter(variants[1]['query'].split())
        assert variants[0]['arguments']!=variants[1]['arguments']
        records.extend(variants)
assert len(records)==144 and len({r['pair_id'] for r in records})==72
out=ROOT/'data/CONTROLLED_BINDING_V1';out.mkdir(exist_ok=True)
path=out/'DEV_BINDING.jsonl'
path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in records)+'\n',encoding='utf-8')
manifest=dict(version='controlled_binding_v1',n=len(records),pairs=72,source_groups=len(groups),
              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()},
              purpose='Swap only field roles for copy versus arithmetic; both fields numeric, same schema and token bag per pair',
              token_check='Whitespace multiset checked locally; actual model tokenizer multiset equality mandatory on server',
              limits='Exploratory DEV operands reused, 72 dependent pairs from 24 groups; novel request templates; no training')
(out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
