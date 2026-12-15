"""Versioned demand labels from split-local controlled sources; no native labels."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1]
GROUPS={'copy_number':0,'add':1,'subtract':1,'percent':1,'date_iso':2,'lowercase':2}
TEXT={
 'TRAIN':['Search the catalog for {word} and return at most {limit} entries.',
          'Find records matching {word}, limited to {limit} results.',
          'Look up {word}; request {limit} matching items.',
          'Retrieve up to {limit} entries for the search phrase {word}.',
          'Please search for {word} with a result limit of {limit}.',
          'I need {limit} search results for {word}.'],
 'CALIB':['Run a search using {word} as the query, with {limit} results maximum.',
          'Show no more than {limit} records matching the phrase {word}.'],
 'DEV':['Request a catalog lookup of {word} capped at {limit} items.',
        'Find at most {limit} catalog entries under the phrase {word}.']}
NUM={
 'TRAIN':['Ask the service to {action}.','Use the tool to {action}.','Call the calculator to {action}.',
          'Have the API {action}.','Please invoke the service to {action}.','Request that the calculator {action}.'],
 'CALIB':['Send a tool request to {action}.','I want the service to {action}.'],
 'DEV':['Invoke the API so it will {action}.','Submit the two inputs to the calculator to {action}.']}

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))

def paired_dev(rows):
    shuffled=list(rows);random.Random(20261225).shuffle(shuffled);n=len(rows)//2
    left,right=shuffled[:n],shuffled[n:];field=lambda r:next(iter(r['arguments']))
    for i in range(n):
        if field(left[i])==field(right[i]):
            j=next(j for j in range(n) if j!=i and field(left[i])!=field(right[j]) and field(left[j])!=field(right[i]))
            right[i],right[j]=right[j],right[i]
    result=[]
    for a,b in zip(left,right):
        for target in (a,b):
            result.append(dict(target,tool=dict(name='demand_pair_'+hashlib.sha256((a['query_id']+b['query_id']).encode()).hexdigest()[:8],
                description='Record both requested results in one call.',parameters={**a['tool']['parameters'],**b['tool']['parameters']}),
                query='Return both requested results. '+a['query']+' '+b['query'],target_field=field(target),source_group_ids=[a['group_id'],b['group_id']]))
    return result

def neutralize_identifiers(row):
    # All classes use the same identifier style. Labels and subtype never enter names.
    mapping={field:'arg_'+hashlib.sha256(field.encode()).hexdigest()[:8] for field in row['tool']['parameters']}
    assert len(set(mapping.values()))==len(mapping)
    query=row['query']
    for field in sorted(mapping,key=len,reverse=True):query=query.replace(field,mapping[field])
    tool=dict(row['tool'],name='tool_'+hashlib.sha256(row['tool']['name'].encode()).hexdigest()[:8],
              parameters={mapping[k]:v for k,v in row['tool']['parameters'].items()})
    result=dict(row,query=query,tool=tool,target_field=mapping[row['target_field']],arguments={mapping[k]:v for k,v in row['arguments'].items()})
    if 'operations_by_field' in result:result['operations_by_field']={mapping[k]:v for k,v in result['operations_by_field'].items()}
    return result


def build():
    out=ROOT/'data/DEMAND_SCOPE_V1R1';assert not out.exists();out.mkdir()
    manifest=dict(version='demand_scope_v1',revision=1,sha256={},source_sha256={},counts={},templates=dict(text=TEXT,numeric=NUM),
                  identity_policy='All tool/field identifiers use the same label-independent hash style; preliminary V1 unused')
    split_groups={}
    for split in ('TRAIN','CALIB','DEV'):
        path=ROOT/'data/CONTROLLED_OPS_V1'/(split+'.jsonl');source=read(path)
        manifest['source_sha256'][path.relative_to(ROOT).as_posix()]=digest(path)
        if split=='DEV':base=paired_dev(source)
        else:
            path=ROOT/'data/CONTROLLED_LOCAL_TRAIN_V1'/(split+'.jsonl');base=read(path)
            manifest['source_sha256'][path.relative_to(ROOT).as_posix()]=digest(path)
        rows=[dict(r,demand_class=GROUPS[r['operation']],demand_subtype=r['operation']) for r in base]
        for i,r in enumerate(x for x in source if x['operation']=='copy_number'):
            token=hashlib.sha256(r['group_id'].encode()).hexdigest()[:8]
            first,second='input_'+token,'other_'+token
            a,b=float(r['operands']['a']),float(r['operands']['b']);assert a.is_integer() and b.is_integer();a,b=int(a),int(b)
            word=r['operands']['word'];limit=abs(b)%20+1
            for kind in ('text','api_numeric'):
                if kind=='text':
                    params={first:dict(type='string',description='Search phrase, passed with its spelling and capitalization preserved.'),
                            second:dict(type='integer',description='Maximum number of matching records to retrieve.')}
                    query=TEXT[split][i%len(TEXT[split])].format(word=json.dumps(word),limit=limit)
                    tool_desc='Search a catalog for the supplied phrase.';target=first;answer=word
                else:
                    action=[f'add {a} and {b}',f'subtract {b} from {a}',f'calculate {a} percent of {b}'][i%3]
                    params={first:dict(type='number',description='The first input number supplied to the calculator, before calculation.'),
                            second:dict(type='number',description='The second input number supplied to the calculator, before calculation.')}
                    query=NUM[split][i%len(NUM[split])].format(action=action)
                    tool_desc=['Add the first input number to the second input number.',
                               'Subtract the second input number from the first input number.',
                               'Compute the first input number percent of the second input number.'][i%3]
                    target=first if (i//2)%2==0 else second;answer=a if target==first else b
                if i%2:params=dict(reversed(list(params.items())))
                row=dict(query_id=r['query_id']+'_'+kind,family_id=r['family_id'],group_id=r['group_id'],split=split,
                    tool=dict(name='service_'+token,description=tool_desc,parameters=params),query=query,arguments={target:answer},
                    target_field=target,demand_class=0,demand_subtype=kind,source_group_ids=[r['group_id']],source_query_id=r['query_id'],
                    operands=r['operands'],construction='demand_scope_v1')
                assert target in params and (kind!='text' or answer==word)
                rows.append(row)
        rows=[neutralize_identifiers(r) for r in rows]
        assert len(rows)==len(source)*4//3 and len({r['query_id'] for r in rows})==len(rows)
        for r in rows:
            assert len(r['arguments'])==1 and r['target_field'] in r['tool']['parameters']
            assert next(iter(r['arguments']))==r['target_field']
        split_groups[split]={g for r in rows for g in r['source_group_ids']}
        path=out/(split+'.jsonl');path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        manifest['sha256'][path.name]=digest(path)
        manifest['counts'][split]=dict(n=len(rows),classes=dict(Counter(r['demand_class'] for r in rows)),
            subtypes=dict(Counter(r['demand_subtype'] for r in rows)),positions=dict(Counter(list(r['tool']['parameters']).index(r['target_field']) for r in rows)))
    assert not split_groups['TRAIN']&split_groups['CALIB'] and not split_groups['TRAIN']&split_groups['DEV'] and not split_groups['CALIB']&split_groups['DEV']
    (out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(manifest['counts']))

if __name__=='__main__':build()
