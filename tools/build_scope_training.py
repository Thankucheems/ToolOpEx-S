"""Equal-example-count scope coverage controls, derived from TRAIN/CALIB only."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))

out=ROOT/'data/SCOPE_TRAIN_V1';assert not out.exists();out.mkdir()
v1=ROOT/'data/DEMAND_SCOPE_V1R1';v2=ROOT/'data/DEMAND_SCOPE_V2'
for path in (v1,v2):
    manifest=json.loads((path/'MANIFEST.json').read_text())
    for split in ('TRAIN','CALIB'):assert sha(path/(split+'.jsonl'))==manifest['sha256'][split+'.jsonl']
old=read(v1/'TRAIN.jsonl');full=read(v2/'TRAIN.jsonl');calib=read(v2/'CALIB.jsonl')
assert len(old)==2304 and len(full)==2880 and len(calib)==288 and full[:2304]==old
core=old[:1728];counts=Counter(r['demand_subtype'] for r in core)
assert len(counts)==6 and set(counts.values())=={288}
pools=defaultdict(list)
for r in core:pools[r['demand_subtype']].append(r)
for pool in pools.values():pool.sort(key=lambda r:hashlib.sha256(r['query_id'].encode()).hexdigest())
mapping=[]
def repeats(n,condition):
    rows=[]
    for i in range(n):
        for op in sorted(pools):
            source=pools[op][i];q=source['query_id']+'__scope_'+condition+'_repeat'
            rows.append(dict(source,query_id=q))
            mapping.append(dict(condition=condition,query_id=q,source_query_id=source['query_id'],operation=op))
    return rows
sets={'A_TRAIN':core+repeats(192,'A'),'B_TRAIN':old+repeats(96,'B'),'C_TRAIN':full,'CORE_TRAIN':core,'CALIB':calib}
assert sets['A_TRAIN'][:1728]==sets['B_TRAIN'][:1728]==sets['C_TRAIN'][:1728]
train_groups={g for r in full for g in r['source_group_ids']};calib_groups={g for r in calib for g in r['source_group_ids']}
assert not train_groups&calib_groups
manifest=dict(version='scope_train_v1',sha256={},sources={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in (v1/'TRAIN.jsonl',v2/'TRAIN.jsonl',v2/'CALIB.jsonl')},
    counts={},construction='Equal 2880 target units; A repeat core, B preserve negatives plus repeat, C native TRAIN-schema counterfactuals; CALIB shared',
    repeats='Intentional identical model-input supervision; only log query_id differs',repeat_map=mapping)
for name,rows in sets.items():
    if name.endswith('TRAIN') and name!='CORE_TRAIN':assert len(rows)==2880
    assert len({r['query_id'] for r in rows})==len(rows)
    for r in rows:assert set(r['arguments'])=={r['target_field']} and r['target_field'] in r['tool']['parameters']
    path=out/(name+'.jsonl');path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    manifest['sha256'][path.name]=sha(path)
    manifest['counts'][name]=dict(n=len(rows),subtypes=dict(Counter(r['demand_subtype'] for r in rows)),
        positions=dict(Counter(list(r['tool']['parameters']).index(r['target_field']) for r in rows)),
        target_types=dict(Counter(r['tool']['parameters'][r['target_field']]['type'] for r in rows)),
        unique_source_groups=len({g for r in rows for g in r['source_group_ids']}))
(out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in manifest['counts'].items()}))
