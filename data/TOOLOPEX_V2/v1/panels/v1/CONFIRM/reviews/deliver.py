from audit import *
out=Path('reviews')
ids=set()
total=0
seen={}
leaf_count=0
def typed(path,val,spec):
 if spec['type']=='array':
  assert type(val)==list and len(val)==2
  for i,item in enumerate(val):
   assert type(item)==dict and set(item)==set(spec['items']['required'])
   for k,v in item.items():
    yield from typed(f'{path}[{i}].{k}',v,spec['items']['properties'][k])
 else:
  assert type(val) in {'string':(str,), 'boolean':(bool,), 'number':(int,float)}[spec['type']]
  if 'enum' in spec:assert val in spec['enum']
  yield path,val
def verify(r,ans):
 global leaf_count
 assert set(ans)==set('id arguments field_evidence operation_hypotheses ambiguities'.split())
 assert ans['id']==r['id'] and r['id'] not in ids
 ids.add(r['id'])
 params=r['tool']['parameters']
 assert set(r['tool']['required'])<=set(ans['arguments'])<=set(params)
 assert ans['arguments']
 leaves=dict((p,v) for k,val in ans['arguments'].items() for p,v in typed(k,val,params[k]))
 assert set(leaves)==set(ans['field_evidence'])==set(ans['operation_hypotheses'])
 leaf_count+=len(leaves)
 norm={params[k]['description'].split()[0]:v for k,v in ans['arguments'].items()}
 assert seen.setdefault(r['query'],norm)==norm
 for path,v in leaves.items():
  extracts=ans['field_evidence'][path]
  assert extracts and all(e and e in r['query'] for e in extracts)
  e=extracts[0]
  hypothesis=ans['operation_hypotheses'][path]
  assert hypothesis['operation'] and hypothesis['api_computation_required'] is False
  if not hypothesis['caller_computation_required'] and type(v)!=bool:assert str(v) in e
  nums=[int(n) for n in re.findall(r'\d+',e)]
  if type(v)==bool:assert v==(' on.' in e)
  if type(v) in (int,float):
   if 'measurement' in e:
    assert v==(-1 if 'second minus first' in e else 1)*(nums[0]-nums[1])
   elif 'minimum' in e:assert v==sorted(nums)[-1]
   elif 'refund' in e:assert v==nums[0]-(nums[1] if 'after' in e else 0)
   elif 'fraction' in e or ' cm.' in e:assert Decimal(str(v))*100==nums[0]
   elif 'units' in e:assert v==nums[0]*nums[1]
   elif '[0].cost' in path:assert v==sum(nums[1:3])
   elif '[1].cost' in path:assert v==nums[-1]
   elif 'charges' in e:assert v==sum(nums)
   elif 'points' in e:assert v==nums[0]
   else:assert v==int(re.search('requested count (?:is )?([0-9]+)',e)[1])
  elif 'decimal' in e:
   if 'remaining length' in e:
    expected=nums[0]*100-nums[1]*(100 if 'by '+str(nums[1])+' meters' in e else 1)
   else:expected=sum(nums)
   assert v==str(expected)+'.00'
  elif 'date field' in e and 'converted text' in e:
   fmt=next(x for x in ['YYYYMMDD','YYYY-MM-DD','MM/DD/YYYY','DD/MM/YYYY'] if x in e)
   date=datetime.strptime(e.split('"')[1],'%B %d, %Y')
   assert v==fmt.replace('YYYY',str(date.year)).replace('MM',str(date.month).zfill(2)).replace('DD',str(date.day).zfill(2)),(e,v,date,fmt)
  elif 'read access' in e or 'who can read' in e:
   desc=next(p['description'] for p in params.values() if 'enum' in p)
   if 'supplied alternative access code followed' in e:assert v.split('/')[0]==e.split('"')[1]
   else:
    word='staff' if 'staff only' in e else 'only the owner' if 'owner' in e else 'anyone'
    assert v.split('/')[0]+' means '+word in desc
  elif 'one "' in e:
   a,b,sep=e.split('"')[1::2]
   assert v==(a.lower() if 'caption' in e else a)+sep+(b.lower() if 'both codes' in e else b)
  elif 'uppercase' in e or 'lowercase' in e:
   if 'verbatim' not in e:assert v==(v.upper() if 'uppercase' in e else v.lower()) and v.lower() in e.lower()
for p,rs in zip(paths,rows):
 answers=[solve(r) for r in rs]
 assert all(answers)
 for r,a in zip(rs,answers):verify(r,a)
 target=out/p.name
 target.write_text(''.join(json.dumps(a,ensure_ascii=False,separators=(',',':'))+'\n' for a in answers),encoding='utf8')
 assert [json.loads(line) for line in target.read_text('utf8').splitlines()]==answers
 total+=len(rs)
assert len(paths)==76 and len(ids)==total==3800 and len(reps)==len(rules)
assert {p.name for p in paths}=={p.name for p in out.glob('r*.jsonl')}
assert set(reps.values())<=initial|extra
log=dict(files=len(paths),rows=total,unique_ids=len(ids),leaves=leaf_count,ambiguities=0,inspected_sample_ids=[r['id'] for r in allrows if r['id'] in initial|extra],
 sampled_count=len(initial|extra),first_five_per_file=len(initial),additional_construction_samples=len(extra),
 method='Inspected the first five English queries and tool names in each file and additional examples covering construction variants. Read the visible parameter descriptions to resolve field roles and access codes. Developed local anchored rules for recurring clauses. Every query was fully consumed with one rule per clause after removal of optional correspondence context. Checked role and object consistency, unique targets, values, evidence, types, enumeration membership, arithmetic, date formatting, ID order and serialized output. No external sources or API calls.',
 interpretation='Field paths use zero-based brackets and dotted object keys. Evidence is verbatim from the request. Caller computation includes transformations, formatting, comparisons and schema code lookup. Selection, verbatim copying and direct Boolean encoding are marked separately in the operation text. API computation means derivation by the editing endpoint itself. Its parameters take the final values. Only explicit edits are included.',
 limitations='Sampled reading with deterministic processing of every row. This is not a separate manual adjudication of each row. The grammar is specific to these blind inputs. No reference answers, downstream implementation or execution results were available for comparison.')
(out/'REVIEW_LOG.json').write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding='utf8')
print({k:v for k,v in log.items() if type(v)==int})


