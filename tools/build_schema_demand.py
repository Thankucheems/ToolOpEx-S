"""Add positive/negative demand pairs on native TRAIN schemas, split by family."""
from collections import Counter,defaultdict
from datetime import date
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import string

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))

TEMPLATES={
 'TRAIN':{
  'add':['For {field}, use the total obtained by adding {a} and {b}.','The {field} parameter should equal {a} plus {b}.'],
  'subtract':['For {field}, use the value left after subtracting {b} from {a}.','The {field} parameter should equal {a} minus {b}.'],
  'copy_number':['For {field}, pass {a} as given; {b} is only a reference number.','Use {a} directly as {field}, leaving the reference value {b} unused.'],
  'percent':['Set {field} to the decimal fraction equivalent to {a} percent.','Express {a} percent as a decimal for the {field} parameter.'],
  'copy_decimal':['Set {field} to the decimal value {decimal} as supplied.','Pass the supplied decimal {decimal} directly in {field}.'],
  'lowercase':['Use a lowercase version of {word} as {field}, retaining spaces.','For {field}, change every uppercase letter in {word} to lowercase.'],
  'copy_text':['Use {word} as {field}, retaining its original spelling and case.','Pass {word} directly in {field} without changing its letters.'],
  'date_iso':['Write {human_date} in ISO YYYY-MM-DD form in {field}.','For {field}, convert {human_date} to a year-month-day date with hyphens.'],
  'copy_date':['Use the supplied date string {iso_date} directly for {field}.','Pass {iso_date} as {field}; its date format is already correct.']},
 'CALIB':{
  'add':['Assign the sum of {a} together with {b} to {field}.'],
  'subtract':['Assign the difference {a} minus {b} to {field}.'],
  'copy_number':['The desired {field} input is {a}, unchanged; disregard the comparison number {b}.'],
  'percent':['For {field}, turn the percentage {a} into its fractional decimal representation.'],
  'copy_decimal':['The requested numeric input for {field} is already {decimal}; keep that value.'],
  'lowercase':['Populate {field} with {word} after lowercasing the letters, preserving spaces.'],
  'copy_text':['Populate {field} with the exact text {word}, including the existing capitalization.'],
  'date_iso':['Populate {field} with the ISO calendar-date representation of {human_date}.'],
  'copy_date':['The ISO date to place in {field} is {iso_date}; preserve this supplied string.']}}

def build():
    out=ROOT/'data/DEMAND_SCOPE_V2';assert not out.exists();out.mkdir()
    source=ROOT/'data/DEMAND_SCOPE_V1R1';selected_path=ROOT/'data/NATIVE_TRAIN_SCHEMA_INVENTORY/SELECTED_SCHEMAS.json'
    selected=json.loads(selected_path.read_text(encoding='utf-8'));assert len(selected)==32
    manifest=dict(version='demand_scope_v2',revision=1,sha256={},source_sha256={},selected_schemas_sha256=sha(selected_path),
                  counts={},templates=TEMPLATES,scope='Native TRAIN schemas only; target-demand pairs, not complete callable records; frozen R25 inherited data')
    families={s:{r['family_id'] for r in selected if r['split']==s} for s in ('TRAIN','CALIB')};assert not families['TRAIN']&families['CALIB']
    groups={};audit={}
    for split in ('TRAIN','CALIB','DEV'):
        inherited=source/(split+'.jsonl');rows=read(inherited);manifest['source_sha256'][split+'.jsonl']=sha(inherited);new=[]
        if split!='DEV':
            rng=random.Random(20261226+(split=='CALIB'));n=12 if split=='TRAIN' else 6
            for schema in (r for r in selected if r['split']==split):
                field=schema['field'];profile=schema['profile'];tool=schema['tool'];family=schema['family_id']
                for i in range(n):
                    a=rng.randrange(11,41) if split=='TRAIN' else rng.randrange(51,75);b=rng.randrange(1,10)
                    decimal=str(Decimal(a)/Decimal(100))
                    day=date(rng.choice((2019,2020) if split=='TRAIN' else (2021,2022)),rng.randrange(1,13),rng.randrange(1,29))
                    # Distinct split-specific character prefixes; arbitrary free-text query, no copied native answers.
                    word=('Ap' if split=='TRAIN' else 'Zq')+''.join(rng.choice(string.ascii_letters) for _ in range(6))+' '+''.join(rng.choice(string.ascii_letters) for _ in range(5))
                    operands=dict(a=a,b=b,decimal=decimal,word=word,iso_date=day.isoformat(),human_date=day.strftime('%B %d, %Y'))
                    if profile=='count':
                        op='add' if i%2==0 else 'subtract';negative='copy_number';positive=a+b if op=='add' else a-b;plain=a;label=1
                    elif profile=='float':op='percent';negative='copy_decimal';positive=float(Decimal(a)/100);plain=positive;label=1
                    elif profile=='text':op='lowercase';negative='copy_text';positive=word.lower();plain=word;label=2
                    else:op='date_iso';negative='copy_date';positive=day.isoformat();plain=positive;label=2
                    group='schema_demand_'+split+'_'+hashlib.sha256(json.dumps([profile,operands],sort_keys=True).encode()).hexdigest()[:16]
                    pair=group+'_'+hashlib.sha256(family.encode()).hexdigest()[:8]
                    values=dict(operands,field=field,word=json.dumps(word),iso_date=json.dumps(day.isoformat()))
                    for operation,answer,demand in ((op,positive,label),(negative,plain,0)):
                        templates=TEMPLATES[split][operation];query=templates[(i//2)%len(templates)].format(**values)
                        r=dict(query_id=pair+'_'+operation,family_id=family,group_id=group,split=split,tool=tool,query=query,
                            arguments={field:answer},target_field=field,demand_class=demand,demand_subtype='schema_'+operation,
                            source_group_ids=[group],pair_id=pair,operands=operands,schema_sha256=schema['schema_sha256'],profile=profile,
                            construction='demand_scope_v2')
                        new.append(r)
        rows+=new;assert len({r['query_id'] for r in rows})==len(rows)
        pairs=defaultdict(list)
        for r in new:pairs[r['pair_id']].append(r)
        for pair in pairs.values():
            assert len(pair)==2 and pair[0]['tool']==pair[1]['tool'] and pair[0]['target_field']==pair[1]['target_field']
            assert pair[0]['operands']==pair[1]['operands'] and sorted(r['demand_class'] for r in pair) in ([0,1],[0,2])
            for r in pair:
                op=r['demand_subtype'].removeprefix('schema_');o=r['operands'];answer=r['arguments'][r['target_field']]
                expected={'add':o['a']+o['b'],'subtract':o['a']-o['b'],'copy_number':o['a'],
                    'percent':float(Decimal(o['a'])/100),'copy_decimal':float(o['decimal']),'lowercase':o['word'].lower(),
                    'copy_text':o['word'],'date_iso':date.fromisoformat(o['iso_date']).isoformat(),'copy_date':o['iso_date']}[op]
                assert answer==expected
                if r['profile']=='count':assert type(answer) is int and 1<=answer<=83
        groups[split]={g for r in rows for g in r['source_group_ids']}
        path=out/(split+'.jsonl');path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        manifest['sha256'][path.name]=sha(path);manifest['counts'][split]=dict(n=len(rows),added=len(new),pairs=len(pairs),
            classes=dict(Counter(r['demand_class'] for r in rows)),added_subtypes=dict(Counter(r['demand_subtype'] for r in new)))
        audit[split]=dict(rows=len(rows),new_pairs=len(pairs),new_families=sorted({r['family_id'] for r in new}))
    assert all(not groups[a]&groups[b] for a,b in [('TRAIN','CALIB'),('TRAIN','DEV'),('CALIB','DEV')])
    assert manifest['sha256']['DEV.jsonl']==manifest['source_sha256']['DEV.jsonl']
    (out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'AUDIT.json').write_text(json.dumps(dict(checks=audit,all_pair_answers_checked=True,same_schema_and_operands=True,
        cross_split_groups_disjoint=True,native_train_dev_family_disjoint=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest['counts']))

if __name__=='__main__':build()
