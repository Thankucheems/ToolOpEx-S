"""Versioned, executable six-operation corpus; no model-produced answers."""
from collections import Counter,defaultdict
from datetime import date,timedelta
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import string

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/CONTROLLED_OPS_V1'
OPS={'copy_number':0,'add':1,'subtract':1,'percent':1,'date_iso':2,'lowercase':2}
PLACEHOLDERS={'copy_number':{'field','a'},'add':{'field','a','b'},'subtract':{'field','a','b'},
              'percent':{'field','a'},'date_iso':{'field','month','day','year'},'lowercase':{'field','word'}}
MONTHS='January February March April May June July August September October November December'.split()


def answer(op,values):
    a,b=Decimal(values['a']),Decimal(values['b'])
    if op=='copy_number':return int(a)
    if op=='add':return int(a+b)
    if op=='subtract':return int(a-b)
    if op=='percent':return float(a/100)
    if op=='date_iso':return date(values['year'],MONTHS.index(values['month'])+1,values['day']).isoformat()
    return values['word'].lower()


def verify(row):
    op=row['operation'];v=row['operands'];value=next(iter(row['arguments'].values()))
    if op=='copy_number':assert str(value)==v['a']
    elif op=='add':assert value-int(v['b'])==int(v['a'])
    elif op=='subtract':assert value+int(v['b'])==int(v['a'])
    elif op=='percent':assert Decimal(str(value))*100==Decimal(v['a'])
    elif op=='date_iso':
        parsed=date.fromisoformat(value)
        assert parsed.strftime('%B')==v['month'] and parsed.year==v['year'] and parsed.day==v['day']
    else:assert value.isascii() and value==''.join(chr(ord(c)+32) if 'A'<=c<='Z' else c for c in v['word'])


def main():
    templates=json.loads((OUT/'templates_candidate.json').read_text(encoding='utf-8'))
    assert len(templates)==48 and len({t['id'] for t in templates})==48
    for t in templates:
        assert {f for _,f,_,_ in string.Formatter().parse(t['template']) if f}==PLACEHOLDERS[t['operation']]
    groups=defaultdict(list)
    for t in templates:groups[t['operation'],t['split']].append(t)
    rng=random.Random(20261208)
    # Randomized, disjoint operand groups in a common range avoid a range-shift confound.
    numbers=rng.sample(list(range(-999,1000)),1000)
    dates=rng.sample(list(range(365*50)),1000)
    rows=defaultdict(list);group_index=0
    for split,nfamilies,nvalues in (('TRAIN',48,12),('CALIB',8,6),('DEV',8,6)):
        for family in range(nfamilies):
            kind='number' if family%2==0 else 'string'
            fid=f'controlled_v1_{split}_{family:02}'
            suffix=hashlib.sha256(fid.encode()).hexdigest()[:8]
            field='result_'+suffix
            tool={'name':'record_'+suffix,'description':'Record the single result requested by the user.',
                  'parameters':{field:{'type':kind,'description':'The requested result, computed or formatted exactly as instructed.'}}}
            for ordinal in range(nvalues):
                group_index+=1
                dt=date(1990,1,1)+timedelta(days=dates[group_index])
                chars=''.join(rng.choice(string.ascii_lowercase) for _ in range(8))
                word=''.join(c.upper() if i%2==0 else c for i,c in enumerate(chars))
                values=dict(field=field,a=str(numbers[group_index]),b=str(rng.randint(-250,250)),
                            month=MONTHS[dt.month-1],day=dt.day,year=dt.year,word=word)
                operations=list(OPS)[:4] if kind=='number' else list(OPS)[4:]
                for op in operations:
                    pool=groups[op,'dev' if split=='DEV' else 'train']
                    template=pool[(ordinal+family)%len(pool)]
                    row=dict(query_id=f'{fid}_{ordinal:02}_{op}',family_id=fid,group_id=f'{fid}_{ordinal:02}',
                             split=split,tool=tool,query=template['template'].format(**values),
                             arguments={field:answer(op,values)},operation=op,expert_index=OPS[op],
                             operands={k:v for k,v in values.items() if k!='field'},template_id=template['id'],
                             construction='controlled_ops_v1')
                    verify(row);rows[split].append(row)
    # Cross-split grouping, identity, full requests, operand-bearing unit independence.
    checks={}
    for kind,fn in [('ids',lambda r:r['query_id']),('groups',lambda r:r['group_id']),
                    ('families',lambda r:r['family_id']),('requests',lambda r:r['query']),
                    ('numeric_a',lambda r:r['operands']['a'] if r['operation']=='copy_number' else None),
                    ('date',lambda r:next(iter(r['arguments'].values())) if r['operation']=='date_iso' else None),
                    ('word',lambda r:r['operands']['word'].lower() if r['operation']=='lowercase' else None)]:
        sets={s:{fn(r) for r in rr}-{None} for s,rr in rows.items()}
        for a,b in [('TRAIN','CALIB'),('TRAIN','DEV'),('CALIB','DEV')]:
            assert not sets[a]&sets[b],(kind,a,b)
        checks[kind]='disjoint'
    manifest={'version':'controlled_ops_v1','seed':20261208,'checks':checks,'counts':{},'sha256':{},
              'template_review':'48/48 primary-agent semantic review; arithmetic direction, percent division, date and case semantics checked',
              'limitations':['single output field','oracle operation routing','template-based requests','lowercase operands are ASCII pseudowords','DEV is exploratory; no TEST']}
    for split,rr in rows.items():
        path=OUT/(split+'.jsonl')
        text='\n'.join(json.dumps(r,ensure_ascii=False) for r in rr)+'\n'
        path.write_text(text,encoding='utf-8')
        manifest['sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        manifest['counts'][split]=dict(n=len(rr),families=len({r['family_id'] for r in rr}),operations=dict(Counter(r['operation'] for r in rr)))
    manifest['sha256']['templates_candidate.json']=hashlib.sha256((OUT/'templates_candidate.json').read_bytes()).hexdigest()
    (OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
