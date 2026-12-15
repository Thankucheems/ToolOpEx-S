from review_examples import *
import calendar
# A separate transcription of the displayed schemas for checking field and enum mappings.
mapping={
 'edit_factory_slip':'top_line charge_list quantity email_contact stamp contact_name slip_id scope FAY-T FAY-O FAY-ALL',
 'edit_parking_slip':'display bill_lines number email_enabled date_line name_line record_tag permission PAG-2 PAG-1 PAG-P',
 'edit_volunteering_slip':'banner bill quantity send_mail date_line reach serial read_access VOG-TEAM VOG-1 VOG-P',
 'edit_grocery_slip':'display charge_list number send_mail date_label liaison job_key share_with GRY-T GRY-SELF GRY-ALL',
 'amend_factory_sheet':'caption breakdown numeric_entry send_mail calendar_day point_of_contact job_ref share_with FAY-T FAY-O FAY-ALL',
 'edit_courier_slip':'display charges reading_value email_contact date_entry person docket visibility COR-TEAM COR-1 COR-ALL',
 'edit_theatre_slip':'display charges metric email_enabled on_date point_of_contact slip_id audience THE-2 THE-1 THE-ALL',
 'amend_courier_sheet':'caption bill_lines numeric_entry mail date_line liaison record_tag read_access COR-TEAM COR-1 COR-ALL',
 'amend_theatre_sheet':'caption bill_lines quantity email_contact date_entry name_line serial read_access THE-2 THE-1 THE-ALL',
 'amend_volunteering_sheet':'legend cost_lines numeric_entry notify_contact date_label liaison record_tag audience VOG-TEAM VOG-1 VOG-P',
 'amend_grocery_sheet':'banner bill_lines numeric_slot mail date_line contact_name slip_id scope GRY-T GRY-SELF GRY-ALL',
 'amend_parking_sheet':'top_line charges quantity alert stamp contact_name serial visibility PAG-2 PAG-1 PAG-P'}
def validate(v,spec,key):
 t=spec['type']
 if t=='array':
  assert type(v)==list and len(v)==2
  for i,item in enumerate(v):yield from validate(item,spec['items'],f'{key}[{i}]')
 elif t=='object':
  assert type(v)==dict and set(spec['required'])<=set(v)<=set(spec['properties'])
  for k,val in v.items():yield from validate(val,spec['properties'][k],f'{key}.{k}' if key else k)
 else:
  assert type(v) in {'number':(int,float),'string':(str,),'boolean':(bool,)}[t]
  assert 'enum' not in spec or v in spec['enum']
  yield key
def verify(r,out):
 assert set(out)=={'id','arguments','field_evidence','operation_hypotheses','ambiguities'}
 assert r['id']==out['id']
 t=r['tool']
 params=t['parameters']
 args=out['arguments']
 paths=set(validate(args,dict(type='object',required=t['required'],properties=params),''))
 assert paths==set(out['field_evidence'])==set(out['operation_hypotheses'])
 for k in paths:
  assert out['field_evidence'][k] in r['query'] and out['field_evidence'][k]
  assert out['operation_hypotheses'][k]['operation'] and out['operation_hypotheses'][k]['api_computes'] is False
 fields=mapping[t['name']].split()
 assert list(schema(t)[w] for w in "Printed Ordered Single Whether Date Name Reference Read".split())==fields[:8]
 cap,bill,num,email,date,contact,ref,access,staff,owner,public=fields
 assert set(fields[8:])==set(params[access]['enum'])
 q=strip(r['query'])
 assert all(job in t['description'] for job in re.findall(jobs,r['query']))
 expected={k for k,w in zip(fields,['caption','itemized charges','numeric entry','email','date','contact','reference','read access']) if re.search(r'\b'+w+r'\b',q.lower())}
 if 'existing contact unchanged' in q or ('email' in q and 'contact' in q.lower() and 'name' not in q):expected.discard(contact)
 assert expected==set(args),(expected,set(args))
 if access in args:assert args[access]==(staff if 'staff only' in q else owner if 'owner' in q else public)
 if email in args:assert args[email]==(' on.' in q)
 if date in args:
  mo,dd,yy=re.search(r'"([A-Z][a-z]+) (\d+), (\d{4})"',q).groups()
  mm=f'{list(calendar.month_name).index(mo):02}'
  fmt=re.search(r'[YMD/-]{8,10}',q)[0]
  expected=f'{mo} {dd}, {yy}' if 'untouched' in q or 'source text' in q else fmt.replace('DD',dd).replace('MM',mm).replace('YYYY',yy)
  assert args[date]==expected
 if bill in args:
  a,b,c,d,e=re.search(r'"([^"]+)" (?:for|costs) the combined fees (\d+) and (\d+).*?"([^"]+)" (?:for|costs) (\d+) unchanged',q).groups()
  assert args[bill]==[{'line':a,'cost':int(b)+int(c)},{'line':d,'cost':int(e)}]
 if num in args:
  s=out['field_evidence'][num]
  vals=list(map(int,re.findall(r'\d+',s)))
  a=vals[0]
  if 'count' in s:v=a
  elif 'cm' in s or 'fraction' in s:v=a*.01
  elif 'points' in s:v=a
  elif 'minimum' in s:v=sorted(vals)[-1]
  elif 'refund' in s:v=a-(vals[1] if 'after' in s else 0)
  elif 'measurement' in s:v=(vals[1]-a)*(1 if 'second minus first' in s else -1)
  elif 'units' in s:v=sum([vals[1]]*a)
  else:
   assert 'charges' in s
   v=sum(vals)
  assert abs(v-args[num])<1e-10
 if cap in args:
  s=out['field_evidence'][cap]
  if 'decimal' in s:
   if 'discount' in s:
    n=int(re.search(r'(\d+) units',s)[1])
    p=int(re.search(r'(\d+) (?:each|per unit)',s)[1])
    disc=int(re.search(r'(\d+) discount|discount is (\d+)',s)[1] or re.search(r'discount is (\d+)',s)[1])
    result=sum([p]*n)-sum([disc]*(1 if 'once' in s else n))
   else: result=sum(map(int,re.findall(r'\d+',s)))
   assert args[cap]==str(result)+'.00'
  elif 'Capitalize' in s:
   left,right=re.findall(codes,s)
   sep=re.search(r'one "(.)"',s)[1]
   assert args[cap]==left.upper()+sep+(right if 'first code only' in s else right.upper())
  elif 'name' not in s:assert '"'+args[cap]+'"' in s
 if ref in args:
  s=out['field_evidence'][ref]
  ids=re.findall(codes,s)
  if 'joined' in s or 'separator' in s:
   assert args[ref]==re.search(r'"(.)"',s)[1].join(ids)
  elif 'replacement' in s:assert args[ref]==ids[-1]
  elif 'converted' in s:
   assert args[ref]==(ids[0].lower() if 'lowercase' in s else ids[0].upper())
  else:assert args[ref]==ids[0]
 if contact in args:
  s=out['field_evidence'][contact]
  if 'suggested' in s.lower():assert args[contact] in s
  else:
   names={}
   for role in set(re.findall(roles,s)):
    match=re.search(role+r' is ('+name+r')',s) or re.search('('+name+r') (?:serves as the |as )'+role,s)
    names[role]=match[1]
   for field,key in [('contact',contact),('caption',cap)]:
    if field not in s:continue
    targets=[role for role in names if re.search(field+r' to the '+role+' name|'+role+' name in '+field,s)]
    if not targets:targets=[role for role in names if re.findall(roles,s).count(role)==2]
    [v]=[names[tg] for tg in targets]
    assert args[key]==(v.upper() if 'uppercase' in s else v.lower() if 'lowercase' in s else v)
 return len(paths)
if __name__=='__main__':
 outdir=Path('reviews')
 records={}
 for f,items in files.items():
  records[f]=[]
  for r in items:
   try:
    out=solve(r)
    verify(r,out)
    records[f].append(out)
   except Exception:
    print(ascii(r['query']),ascii(out))
    raise
 for f,items in records.items():
  (outdir/f).write_text(''.join(json.dumps(out,ensure_ascii=False,separators=(',',':'))+'\n' for out in items),encoding='utf8')
 assert set(files)=={p.name for p in outdir.glob('r*.jsonl')}
 total=0
 ids=set()
 for f,items in files.items():
  decoded=[json.loads(s) for s in (outdir/f).read_text(encoding='utf8').splitlines()]
  for r,out in zip(items,decoded,strict=True):
   assert out['id'] not in ids
   ids.add(out['id'])
   total+=verify(r,out)
 assert ids=={r['id'] for r in rows}
 ambiguity_count=sum(bool(out['ambiguities']) for items in records.values() for out in items)
 log=dict(method='Read the first five English requests of each file, the first forty of the first file and the earliest full request for each normalized clause pattern. Reviewed the twelve tool schemas. Applied deterministic rules derived only from the blind English and tools to every clause of every request. Ignored contextual identifiers and numbers. Checked each result against separate per-tool mappings and value checks. Reopened the outputs to check IDs, order, types, enum values, leaf coverage and source substrings.',limitations='Contextual inspection covered the listed sample. Other requests were assessed by the same rules and checks. Case directives cover all letters of each specified code. A discount with no percent sign denotes a fixed amount. The tools describe storing fully supplied values, so api_computes is false for every field. No external answers or API execution were used.',inspected_sample_ids=[rows[i]['id'] for i in sorted(selected)],files=len(files),rows=len(rows),unique_ids=len(ids),sample_size=len(selected),normalized_clause_forms=len(representatives),leaves=total,ambiguous_rows=ambiguity_count)
 (outdir/'REVIEW_LOG.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf8')
 print({k:v for k,v in log.items() if isinstance(v,int)})

