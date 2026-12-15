"""Pair only within TRAIN/CALIB, preserving each supervised source exactly once."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1];source=ROOT/'data/CONTROLLED_OPS_V1';out=ROOT/'data/CONTROLLED_LOCAL_TRAIN_V1'
assert not out.exists();out.mkdir()
manifest=dict(version='controlled_local_train_v1',source_sha256={},sha256={},counts={},pair_seed=20261219)
for split in ('TRAIN','CALIB'):
    path=source/(split+'.jsonl');original=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    rows=list(original);random.Random(20261219).shuffle(rows);half=len(rows)//2;assert half*2==len(rows)
    left,right=rows[:half],rows[half:]
    field=lambda r:next(iter(r['arguments']))
    for i in range(half):
        if field(left[i])!=field(right[i]):continue
        j=next(j for j in range(half) if j!=i and field(left[i])!=field(right[j]) and field(left[j])!=field(right[i]))
        right[i],right[j]=right[j],right[i]
    units={};pairs=Counter();seen=[]
    for i,(a,b) in enumerate(zip(left,right)):
        assert field(a)!=field(b) and a['family_id']!=b['family_id']
        params={**a['tool']['parameters'],**b['tool']['parameters']}
        key=split+'_'+str(i);mapping={field(a):a['operation'],field(b):b['operation']}
        tool=dict(name='local_train_'+hashlib.sha256(key.encode()).hexdigest()[:8],
                  description='Record both requested results in a single call.',parameters=params)
        query='Return both requested results. '+a['query']+' '+b['query']
        pairs[a['operation']+'/'+b['operation']]+=1
        for target in (a,b):
            unit=dict(target,tool=tool,query=query,arguments=dict(target['arguments']),target_field=field(target),
                      operations_by_field=mapping,source_query_ids=[a['query_id'],b['query_id']],
                      source_group_ids=[a['group_id'],b['group_id']],pair_id='local_train_'+key)
            units[target['query_id']]=unit;seen.append(target['query_id'])
    assert Counter(seen)==Counter(r['query_id'] for r in original)
    ordered=[units[r['query_id']] for r in original]
    assert all(a['arguments']==b['arguments'] and a['operation']==b['operation'] for a,b in zip(ordered,original))
    target=out/(split+'.jsonl');target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in ordered),encoding='utf-8')
    manifest['source_sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['sha256'][target.name]=hashlib.sha256(target.read_bytes()).hexdigest()
    manifest['counts'][split]=dict(units=len(ordered),pairs=half,operation_pairs=dict(pairs),
                                 target_positions=dict(Counter(list(r['tool']['parameters']).index(r['target_field']) for r in ordered)))
train_groups={g for r in map(json.loads,(out/'TRAIN.jsonl').read_text(encoding='utf-8').splitlines()) for g in r['source_group_ids']}
calib_groups={g for r in map(json.loads,(out/'CALIB.jsonl').read_text(encoding='utf-8').splitlines()) for g in r['source_group_ids']}
assert not train_groups&calib_groups
manifest['contract']='Only TRAIN/CALIB sources; each target exactly once; original target order and answer preserved; no DEV read'
(out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest['counts']))
