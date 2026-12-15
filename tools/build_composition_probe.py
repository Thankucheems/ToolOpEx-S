"""144 untrained two-field combinations of existing exploratory DEV components."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'data/CONTROLLED_OPS_V1/DEV.jsonl'
pools=defaultdict(list)
for row in map(json.loads,source.read_text(encoding='utf-8').splitlines()):pools[row['operation']].append(row)
ops=sorted(pools);result=[]
for first in ops:
    for second in ops:
        left_by_family={}
        for r in pools[first]:left_by_family.setdefault(r['family_id'],r)
        left=list(left_by_family.values())
        assert len(left)==4
        for i,a in enumerate(left):
            candidates=[r for r in pools[second] if r['family_id']!=a['family_id']]
            b=candidates[(i*7)%len(candidates)]
            params={**a['tool']['parameters'],**b['tool']['parameters']}
            gold={**a['arguments'],**b['arguments']}
            assert len(params)==len(gold)==2
            key=first+'_'+second+'_'+str(i)
            row=dict(query_id='composition_v1_'+key,family_id='composition_v1_'+first+'_'+second,
                     group_id='composition_v1_'+key,split='DEV_COMPOSITION',
                     source_query_ids=[a['query_id'],b['query_id']],source_group_ids=[a['group_id'],b['group_id']],
                     tool=dict(name='combined_'+hashlib.sha256(key.encode()).hexdigest()[:8],
                               description='Record both requested results in a single call.',parameters=params),
                     query='Return both requested results. '+a['query']+' '+b['query'],arguments=gold,
                     operations_by_field={next(iter(a['arguments'])):first,next(iter(b['arguments'])):second})
            result.append(row)
out=ROOT/'data/CONTROLLED_COMPOSITION_V1';out.mkdir(exist_ok=True)
path=out/'DEV_COMPOSITION.jsonl'
path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in result)+'\n',encoding='utf-8')
manifest=dict(version='controlled_composition_v1',n=len(result),ordered_operation_pairs=len(ops)**2,
              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()},
              scope='exploratory DEV components; untrained cross-field composition, not sequential same-field computation')
(out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
assert len(result)==144 and len({r['query_id'] for r in result})==144
print(json.dumps(manifest,indent=2))
