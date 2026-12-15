from pathlib import Path
import json,math,re,collections,datetime
C=collections.Counter
B={p.name:list(map(json.loads,p.read_text(encoding='utf8').splitlines())) for p in sorted(Path('blind/a').glob('batch*.jsonl'))}
R=sum(B.values(),[])
S=sum([v[:max(5,math.ceil(len(v)*0.1))] for v in B.values()],[])
names=r'\b(Noor|Maya|Leo|Pia|Sam|Zain|Jules|Inez|Finn|Cleo|Nora|Bruno)\b'
roles=r'\b(agent|approver|buyer|client|clinician|coordinator|counter|customer|designer|dispatcher|donor|driver|host|inspector|issuer|librarian|operator|organizer|owner|picker|preparer|purchaser|receiver|recipient|renter|retailer|scheduler|sender|sponsor|supervisor|supplier|technician)\b'
g=dict(P='preference policy setting option',A='entries lines details items',D='effective_date date_text date day',R='record_ref identifier ref reference',B='send_notice reminder notify send_alert',V='reading figure value amount',T='label memo display_text note')
def canon(r):
 a,b=r['tool']['description'].split('. ')[0][19:].split(' in ')
 q=r['query'];s=q.lower()
 s=re.sub(r'"[^"]*"','Q',s).replace(a,'J').replace(b,'H')
 s=re.sub(names,'X',s,flags=re.I)
 s=re.sub(roles,'W',s)
 s=re.sub(r'\b\d+(?:\.\d+)?\b','N',s)
 for k,gg in g.items():
  s=re.sub(r'\b('+'|'.join(gg.split())+r')\b',k,s)
 s=re.sub(r'^(regarding our J from the \w+ shift|from the \w+ team at desk N|on the J from batch N)[.,] ','',s)
 return s
def parts(r):
 q=r['query'];a,b=r['tool']['description'].split('. ')[0][19:].split(' in ')
 s=re.sub(r'^(?:regarding our .+? from the \w+ shift|from the \w+ team at desk \d+|on the .+? from batch \d+)[.,] ','',q,flags=re.I)
 s=re.sub(r'^(?:one change request from \w+ for this .+?|this is (?:about the .+? in folder "[^"]*"|for the .+? (?:we discussed with \w+|in the file \w+ sent over))|our .+? appears on page \d+ of the report|i (?:am working through batch \d+ for .+?|have the .+? open now|am looking at the .+? we reviewed on \w+)|(?:following up on support ticket|the checklist in front of me says|my worksheet is marked|the subject of the email was|a follow-up from \w+ on file) "[^"]*")\. ','',s,flags=re.I)
 sent=[m.group().strip() for m in re.finditer(r'(?:[^"?.]|"[^"]*")*[?.]',s)]
 assert ' '.join(sent)==s,(s,sent)
 return sent
def simple(r):
 q=' '.join(parts(r));a,b=r['tool']['description'].split('. ')[0][19:].split(' in ')
 return q.replace(a,'@')
def norm(s,a):
 s=re.sub(r'"[^"]*"','Q',s.lower()).replace(a,'J')
 s=re.sub(names,'X',s,flags=re.I)
 s=re.sub(roles,'W',s)
 s=re.sub(r'\b\d+(?:\.\d+)?\b','N',s)
 for k,gg in g.items():
  s=re.sub(r'\b('+'|'.join(gg.split())+r')\b',k,s)
 s=re.sub(r'^(for this J, |please )','',s)
 return s
pair=r"""^(?:a N%|a fee|add charges N and N\.|another record|before credits|bill components|charges N and N\.|enter N (?:in V|[^%]+ in V)|enter Q exactly|copy Q exactly|could you update T|for N units at N each|for the combined|group of|handle this|i counted|i have Q|i have two|i need the combined|inital fee|initial fee|join Q|keep the R|minimum payable|my T reads|of the|old wording|on this bill|one credit|our formula|put the entire|R Q\.|refund of|set V to the rate|source D|the D is|the R is|the T is|the W is|the base cost|the calculated|the charge is|the charges are|the fee (?:is|was)|the initial|the least|the new charge|the rate|the separate|the total charge|there are|there is a credit|there is no deadline|this J (?:has|needs)|this can|this needs|we need N units and|we need someone|we owe|X is |previous charge|T on file|the .* is N cm\.|fee N\.|we had )"""
def groups(r):
 a=r['tool']['description'].split('. ')[0][19:].split(' in ')[0]
 s=parts(r)
 while s:
  h=norm(s[0],a)
  n=4 if h.startswith('it used') else 1 if ': it has N ' in h else 3 if h.startswith(('we had ','minimum payable ','our formula ')) or h in ('the W is X.','set A to two charges in order.','we need N units.') else 2 if re.match(pair,h) else 1
  raw=' '.join(s[:n]);s=s[n:]
  yield norm(raw,a),raw
def fields(r):
 p=r['tool']['parameters']
 f={}
 for k,gg in g.items():
  f[k],=set(gg.split()).intersection(p)
 assert len(f)==len(p)==7 and r['tool']['required']==[]
 assert all(p[f[k]]['type']==t for k,t in zip('PADRBVT',('string','array','string','string','boolean','number','string')))
 return f
from decimal import Decimal
ops=C()
def solve(r):
 f=fields(r)
 out=dict(id=r['id'],arguments={},field_evidence={},operation_hypotheses={},ambiguities=[])
 for h,raw in groups(r):
  def log(path,op,quote=None):
   ev=quote or raw
   assert ev in r['query']
   out['field_evidence'][path]=ev
   out['operation_hypotheses'][path]=op+'. API stores supplied values and does not calculate.'
   ops[op]+=1
  def put(k,v,op):
   field=f[k]
   assert field not in out['arguments'],(field,v)
   assert re.search(r'\b'+field+r'\b',raw), (field,raw)
   if k=='V':
    v=int(v) if v==int(v) else float(v)
   out['arguments'][field]=v
   if k!='A': log(field,op)
  def case(k,v,op):
   if 'lowercase' in h: put(k,v.lower(),op+' then convert to lowercase')
   elif 'uppercase' in h: put(k,v.upper(),op+' then convert to uppercase')
   else: put(k,v,op+' preserving text')
  q=re.findall(r'"([^"]*)"',raw)
  n=[int(x) for x in re.findall(r'\b\d+\b',re.sub(r'"[^"]*"','',raw))]
  assert len(n)==h.count('N') and len(q)==h.count('Q')
  if 'P' in h:
   if q:
    v,=q
    put('P',v,'Copy literal setting code')
   else:
    settings={'private':'W','public':'everyone','internal':'staff','urgent':'immediately|needs action now|attention right','routine':'next (?:normal|regular|standard)','defer':'no deadline|wait indefinitely|back burner','date_asc':'earliest','date_desc':'latest','cost_asc':'cheapest|lowest price|least expensive','cost_desc':'priciest|highest price|most expensive'}
    v=min((m.start(),k) for k,rx in settings.items() if (m:=re.search(rx,h)))[1]
    put('P',v,'Map request to '+v+' using schema')
   assert v in r['tool']['parameters'][f['P']]['enum']
  elif 'B' in h:
   literal=re.search(r'true|false',h)
   if literal: put('B',literal[0]=='true','Copy literal boolean')
   else:
    y,=re.findall(r'enable|disable|(?<= )off\b|(?<= )on(?=[. ](?:via|$))',h)
    put('B',y in ('enable','on'),'Interpret requested notification state as boolean')
  elif 'D' in h:
   d,=q
   fmt={'yyyymmdd':'%Y%m%d','yyyy-mm-dd':'%Y-%m-%d','mm/dd/yyyy':'%m/%d/%Y','dd/mm/yyyy':'%d/%m/%Y'}
   key=next((k for k in fmt if k in h),None)
   if key:
    date=datetime.datetime.strptime(d,'%B %d, %Y')
    put('D',date.strftime(fmt[key]),'Reformat calendar date as '+key.upper())
   else:
    assert re.search(r'originally|exact|source text',h)
    put('D',d,'Copy original calendar date verbatim')
  elif h.startswith(('for A,','in A,','set A to two charges','put two charges in A')):
   x,y=q
   u,v,w=n
   put('A',[dict(ref=x,amount=u+v),dict(ref=y,amount=w)],None)
   p=f['A']
   for i,ref in enumerate(q):
    log(f'{p}.{i}.ref','Copy line identifier in requested order','"'+ref+'"')
    log(f'{p}.{i}.amount','Copy unchanged second line charge' if i else 'Add both fees for first line')
  elif 'R' in h:
   if 'no spaces' in h:
    x,y,z=q
    sep,last=(y,z) if h.startswith('set R to Q followed by') else (z,y)
    assert sep in ':/_+-' and len(sep)==1 and ' ' not in x+last
    put('R',x+sep+last,'Join the two references in order with supplied separator and no spaces')
   elif 'T' in h:
    ref,txt=q if h.startswith('the R is') else q[::-1]
    put('R',ref,'Copy specified reference verbatim')
    if 'leave' not in h: put('T',txt,'Copy requested note verbatim')
   else:
    v,=q
    case('R',v,'Copy reference')
  elif 'T' in h and q:
   if re.search('skip updating|leave T unchanged',h): continue
   v=q[-1] if h.startswith(('old wording','replace the obsolete')) else q[0]
   put('T',v,'Copy requested note verbatim'+(' and exclude obsolete text' if len(q)==2 else ''))
  elif 'W' in h:
   a,b,target=re.findall(roles,raw)
   assert a!=b and target in (a,b)
   if 'owes' in h:
    u,v,c=n
    result=(u if a==target else v)-c
    put('T',f'{result:.2f}',"Select "+target+"'s balance, subtract credit and format with two decimals")
   else:
    x,y=re.findall(names,raw,flags=re.I)
    who=x if a==target else y
    case('T',who,'Select name by requested role ('+target+')')
    if who.islower() and 'lowercase' not in h and 'uppercase' not in h:
     out['ambiguities'].append('The selected '+target+' is written as "'+who+'". I retained that spelling. The initial could be intended as a capital in "'+who.capitalize()+'".')
  elif 'T' in h:
   assert 'decimal' in h and 'two' in h
   if len(n)==1: value=n[0];op='Read fee'
   elif len(n)==2: value=sum(n);op='Add charges'
   elif 'credit' in h:
    a,b,c=n
    if h.startswith(('one credit','there is a credit')): c,a,b=n
    value=a+b-c;op='Add charges and deduct one credit'
   else:
    assert 'per unit' in h or 'each' in h
    z,a,b=n
    if h.startswith('a fee'): z,a,b=b,z,a
    elif h.startswith('we need'): a,b=b,a
    else: assert h.startswith('for N units')
    if 'entire order' in h: value=z*a+b;op='Multiply unit fee by quantity and add order charge once'
    else: value=z*(a+b);op='Multiply sum of both unit prices by quantity'
   put('T',f'{value:.2f}',op+' then format as plain text with two decimals')
  elif 'V' in h:
   if ' cm' in h:
    cm,=n
    put('V',Decimal(cm)/100,'Convert centimeters to meters by dividing by 100')
   elif 'another record' in h or ' count' in h:
    if h.startswith('enter N'):
     assert len(n)==2 or n[0]==n[1]
     value=n[0]
    else:
     assert len(n)==2
     value=n[1]
    put('V',value,'Select count for the current record')
   elif 'minimum' in h:
    assert len(n)==2
    put('V',max(n),'Choose greater of calculated fee and minimum')
   elif 'refund' in h or 'went back' in h:
    fee,refund=n[::-1] if h.startswith('refund of') else n
    if re.search('before|pre-refund|show what we billed',h):put('V',fee,'Select initial fee before refund')
    else:
     assert re.search('after|post-refund|show what we kept',h)
     put('V',fee-refund,'Subtract refund from initial fee')
   elif '%' in h:
    if any(k in h for k in ('discount','tax','fee is')):
     a,b=n
     put('V',Decimal(a*b)/100,'Multiply base by percentage divided by 100')
    else:
     rate=int(re.search(r'(\d+)%',raw)[1])
     if re.search(r'zero to one|0 to 1\b|fraction of one|proportion of one|unit interval',raw):
      put('V',Decimal(rate)/100,'Convert percentage to fraction of one by dividing by 100')
     else:
      assert re.search('100|a hundred|without the percent sign',raw)
      put('V',rate,'Retain percentage points on 0 to 100 scale')
   elif 'increase' in h or 'difference' in h:
    old,new=n[::-1] if h.startswith('the new') else n
    assert new>old
    put('V',new-old,'Subtract previous charge from current charge')
   elif 'share' in h or 'per-person' in h:
    amount,num=n[::-1] if h.startswith(('group of','there are')) else n
    assert amount%num==0
    put('V',amount//num,'Divide total evenly by number of people')
   elif 'per unit' in h or 'each costs' in h:
    u,v=n
    put('V',u*v,'Multiply unit cost by quantity')
   else:
    assert 'total' in h
    u,v=n
    put('V',u+v,'Add two charges')
  else: raise ValueError(h)
 assert out['arguments']
 return out

def verify(r,res):
 f=fields(r)
 a=res['arguments']
 assert set(a)<=set(f.values())
 leaves=set()
 for k,v in a.items():
  typ=r['tool']['parameters'][k]['type']
  if typ=='array':
   assert len(v)==2
   for i,line in enumerate(v):
    assert set(line)=={'ref','amount'} and type(line['ref'])==str and type(line['amount'])==int
    for sub in line:leaves.add(f'{k}.{i}.{sub}')
   u=res['field_evidence'][k+'.0.amount']
   refs=re.findall(r'"([^"]*)"',u)
   assert refs==[l['ref'] for l in v]
   nums=list(map(int,re.findall(r'\d+',re.sub(r'"[^"]*"','',u))))
   assert v[0]['amount']==sum(nums[:2]) and v[1]['amount']==nums[2]
   continue
  leaves.add(k)
  ev=res['field_evidence'][k]
  assert ev in r['query']
  assert type(v) in {'boolean':(bool,),'string':(str,),'number':(int,float)}[typ]
  w=ev.lower()
  vals=list(map(int,re.findall(r'\d+',re.sub(r'"[^"]*"','',w))))
  lit=re.findall(r'"([^"]*)"',ev)
  if k==f['T'] and re.fullmatch(r'-?\d+\.\d\d',v):
   if 'unit' in w:
    count=int(re.search(r'(\d+) units',w)[1])
    cost=sum(int(m[1])*(1 if 'entire order' in m[2] else count) for m in re.finditer(r'(\d+) (each|per unit|for the entire order)',w))
   elif 'owes' in w:
    debts=dict(re.findall(r'(\w+) owes (\d+)',w))
    who=re.search(r"the (\w+)(?:'s| owes)",w.split('.')[1])[1]
    cost=int(debts[who])-vals[-1]
   elif 'credit' in w:
    credit=int(re.search(r'(?:credit (?:of )?(\d+)|(\d+) credit)',w)[0].replace('credit','').replace('of','').strip())
    cost=sum(vals)-2*credit
   else: cost=sum(vals)
   assert v==str(cost)+'.00',(ev,v,cost)
  if k==f['T'] and lit:
   assert v in lit
   if len(lit)==2 and 'obsolete' in w or 'old' in w:
    assert v in lit
  if k==f['R']:
   if 'no spaces' in w:
    sep,=[x for x in lit if len(x)==1]
    assert v==sep.join(x for x in lit if x!=sep)
   elif 'uppercase' in w: assert v==lit[0].upper()
   elif 'lowercase' in w: assert v==lit[0].lower()
   else: assert v in lit
  if k==f['B']:
   assert v==bool(re.search(r'\btrue\b|enable|notifications on| on\.$',w)),(ev,v)
  if k==f['D']:
   if 'yyyy' in w:
    m=re.search(r'yyyy-mm-dd|yyyymmdd|mm/dd/yyyy|dd/mm/yyyy',w)[0]
    date=datetime.datetime.strptime(lit[0],'%B %d, %Y')
    assert v==m.replace('yyyy',str(date.year)).replace('mm',str(date.month).zfill(2)).replace('dd',str(date.day).zfill(2))
   else: assert v==lit[0]
  if k==f['P']:
   assert v in r['tool']['parameters'][k]['enum']
   if lit: assert v==lit[0]
   else:
    assert re.search({'cost_asc':'cheapest first|cheapest charge|least expensive|lowest price|from cheapest','cost_desc':'priciest charge|most expensive|highest price|from priciest','date_asc':'earliest first|from earliest|earliest date','date_desc':'latest first|from latest|latest date','routine':'next','urgent':'immediately|action now|attention right','defer':'wait|back burner','private':'owner','public':'everyone','internal':'staff'}[v],w),(w,v)
  if k==f['V']:
   if '%' in w:
    if any(word in w for word in ['tax','fee','discount']):assert v==math.prod(vals)/100
    else:
     rate=int(re.search(r'(\d+)%',w)[1])
     assert v==(rate if re.search(r'100|hundred|without the percent sign',w) else rate/100)
   elif 'cm' in w: assert v==vals[0]/100
   elif 'minimum' in w: assert v==max(vals)
   elif 'refund' in w or 'went back' in w:
    fee=vals[int(w.startswith('refund of'))]
    assert v==(fee if re.search(r'before|pre-refund|what we billed',w) else 2*fee-sum(vals))
   elif 'count' in w or 'another record' in w: assert v in vals
   elif 'increase' in w or 'difference' in w: assert v==max(vals)-min(vals)
   elif 'per-person' in w or 'share' in w: assert v==max(vals)/min(vals)
   elif 'unit' in w: assert v==math.prod(vals)
   else:assert v==sum(vals)
 assert set(res['field_evidence'])==set(res['operation_hypotheses'])==leaves
 assert all(x in r['query'] for x in res['field_evidence'].values())

def export():
 root=Path('reviews/a')
 assert len({r['id'] for r in R})==len(R)
 samples={fn:[r['id'] for r in rows[:max(5,math.ceil(0.1*len(rows)))]] for fn,rows in B.items()}
 seen={h for r in S for h,raw in groups(r)}
 ex={}
 for r in R:
  for h,raw in groups(r):
   if h not in seen: ex.setdefault(h,r['id'])
 reviewed=set()
 ambiguous=[]
 leaves=0
 for filename,rows in B.items():
  dest=root/filename
  out=[solve(r) for r in rows]
  body=''.join(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n' for o in out)
  encoded=body.encode('utf-8')
  decoded=[json.loads(line) for line in encoded.decode('utf-8').splitlines()]
  assert decoded==out
  for r,o in zip(rows,decoded):
   assert set(o)=={'id','arguments','field_evidence','operation_hypotheses','ambiguities'} and o['id']==r['id']
   verify(r,o)
   assert o['id'] not in reviewed
   reviewed.add(o['id'])
   if o['ambiguities']: ambiguous.append(o['id'])
   leaves+=len(o['field_evidence'])
  assert dest.write_bytes(encoded)==len(encoded)
 assert reviewed=={r['id'] for r in R}
 log=dict(input='blind/a/batch*.jsonl',batches=len(B),requests=len(reviewed),leaves=leaves,
  sample_rule='First max(5, ceil(0.1 * row count)) per file, in source order.',
  sample_ids=samples,sample_count=len(S),construction_count=len(seen)+len(ex),additional_construction_examples=ex,ambiguity_ids=ambiguous,
  methods=[
  'Inspected schema descriptions, field types, aliases, literal enum choices, nested requirements and optional fields. These tools store updates without performing calculations.',
  'Read the sampled requests in context with the record noun abbreviated and unrelated preambles removed. Retained wording, literal spellings, units, distractors, and field names. Inspected additional clause examples for normalized constructions absent from that sample.',
  'Derived local rules from visible English clauses and schemas only. Matched roles and verbatim spans, honored omissions, mapped settings and notifications, computed requested numbers, converted dates and formatted text.',
  'Verified type and enum constraints, nested order and leaf coverage, evidence substrings and identifier coverage. Cross-checked numerical expressions, percentages, formatted totals, dates, notification states, settings and joins. Corrected and retested the order-level fee and discount rules during review.',
  'Preserved input order and IDs for matching outputs. Validated UTF-8 JSONL serialization in memory and checked byte counts on write.'],
  limitations=[
  'Rule-based review with contextual sample inspection. Requests outside the sample and additional examples were processed programmatically. Repeated phrasings could share a systematic interpretation error.',
  'When a selected name was lowercase following a contextual prefix and no case transformation was requested, retained the source spelling and flagged possible capitalization ambiguity.',
  'Dotted paths use zero-based indices. Evidence for a calculated operand pair may include a full instruction so that requested ordering and operations remain explicit.'])
 (root/'REVIEW_LOG.json').write_text(json.dumps(log,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print({k:v for k,v in log.items() if isinstance(v,int)},len(ambiguous))
if __name__=='__main__':export()

