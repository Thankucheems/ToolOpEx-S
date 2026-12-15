from pathlib import Path
import json,re,collections,math
C=collections.Counter
batches={p.name:[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines()] for p in sorted(Path("blind/b").glob("batch*.jsonl"))}
rows=sum(batches.values(),[])
samples={k:v[:max(5,math.ceil(len(v)*0.10))] for k,v in batches.items()}

contexts={r["tool"]["description"].split(' in ')[0][19:] for r in rows}
services={r["tool"]["description"].split(' in ')[1].split('.')[0] for r in rows}
def disj(s): return '(?:'+'|'.join(sorted(s,key=len,reverse=True))+')'
obj=disj(contexts)
service=disj(services)
def clean(q):
 q=re.sub(r'(?<=\d for )'+service+r'\b','JOB',q)
 q=re.sub(obj+r'\b','OBJ',q)
 q=re.sub(r'^((For this OBJ|On the OBJ from batch \d+|From the \w+ team at desk \d+|Regarding our OBJ from the \w+ shift)[,.] |(This is for the OBJ we discussed with \w+|Our OBJ appears on page \d+ of the report|This is about the OBJ in folder "[^"]+"|A follow-up from \w+ on file "[^"]+"|Following up on support ticket "[^"]+"|My worksheet is marked "[^"]+"|I am looking at the OBJ we reviewed on \w+|One change request from \w+ for this OBJ|I have the OBJ open now|I am working through batch \d+ for JOB|The checklist in front of me says "[^"]+"|The subject of the email was "[^"]+"|This is for the OBJ in the file \w+ sent over)\. )','',q)
 return q

roles=["agent","approver","buyer","client","clinician","coordinator","counter","customer","designer","dispatcher","donor","driver","host","inspector","issuer","librarian","operator","organizer","owner","picker","preparer","purchaser","receiver","recipient","renter","retailer","scheduler","sender","sponsor","supervisor","supplier","technician"]
def sentences(r):
 q=r["query"]
 cleaned=clean(q)
 original=q
 work=cleaned
 ss=[s.strip() for s in re.findall(r'(?:[^".?]|"[^"]*")+[.?]',work)]
 assert ' '.join(ss)==work
 def recover(s):
  gs=re.escape(s).replace('OBJ',obj)
  m=re.search(gs,original)
  assert m, s
  return m.group()
 return list(map(recover,ss))
def norm(s):
 s=re.sub(r'"[^"]*"','Q',s).lower()
 s=re.sub(obj+r'\b','obj',s)
 s=re.sub(r'^for this obj, ','',s)
 s=re.sub(r'\d+','n',s)
 s=re.sub(r'\b'+disj('Cleo Sam Leo Maya Noor Zain Finn Jules Inez Nora Pia Bruno'.lower().split())+r'\b','P',s)
 s=re.sub(r'\b'+disj(roles)+r'\b','R',s)
 s=re.sub(r'\b(?:policy|option|preference|setting)\b','S',s)
 s=re.sub(r'\b(?:figure|reading|value|amount)\b','N',s)
 s=re.sub(r'\b(?:display_text|note|memo|label)\b','T',s)
 s=re.sub(r'\b(?:reference|identifier|record_ref|ref)\b','F',s)
 s=re.sub(r'\b(?:notify|send_notice|send_alert|reminder)\b','B',s)
 s=re.sub(r'\b(?:effective_date|date|date_text|day)\b','D',s)
 s=re.sub(r'\b(?:lines|details|items|entries)\b','A',s)
 s=re.sub(r'(?:(?:\w+ )?\w+) (length|width|height)',r'measure',s)
 s=re.sub(r'\b(?:billed A|rented A|books|guests|parcels|passengers|patients|attendees|cartons|parts|payments|posters|tickets|sensors|A)\b','U',s)
 s=re.sub(r'\b(?:dd/mm/yyyy|mm/dd/yyyy|yyyy-mm-dd|yyyymmdd)\b','fmt',s)
 return s.strip('.?')

def segments(r):
 ss=sentences(r)
 while ss:
  f=norm(ss[0])
  ct=1
  if f=='it used to cost n': ct=4
  elif f in ['the R is P','we had n U last time','set U to two charges in order','we need n units','minimum payable n','put q in F','please put q in F','set F to q']:ct=3
  elif f.startswith(('F q','P is ','a fee ','a n%','another record','before credits','bill components','charges n','copy q exactly','could you update T','enter n U ','enter n units ','enter n in N ','enter q exactly','for the combined','group of','handle this','i counted','i have q','i have two','i need the combined','initial fee','join q','keep the F','my T','of the','old wording','on this bill','one credit','previous charge','refund of','set N to the rate','source D','the D is','the F is','the R is','the base cost','the calculated fee','the charge is','the charges are','the fee is','the fee was','the initial fee','the least expensive','the new charge','the rate is','the separate charges','the total charge','there are','there is a credit','there is no deadline','this can','this needs','this obj needs','we need n units and','we need someone','we owe','put the entire T','for n units at n each')) or f in ['add charges n and n','fee n','measure is n cm','the measure is n cm']:ct=2
  assert len(ss)>=ct,(ss,f,ct,r)
  q=' '.join(ss[:ct])
  assert q in r['query']
  yield q
  ss=ss[ct:]

from datetime import datetime
kinds={'Text':'T','Calendar':'D','Numeric':'N','Whether':'B','Requested':'S','Reference':'F','Individual':'U'}
def schema(r):
 p=r['tool']['parameters']
 assert len(p)==7 and r['tool']['required']==[]
 d={kinds[v['description'].split()[0]]:k for k,v in p.items()}
 assert len(d)==7
 return d
def solve(r):
 d=schema(r)
 args={};evidence={};ops={};amb=[]
 for q in segments(r):
  n=norm(q)
  quoted=re.findall(r'"([^"]*)"',q)
  lower=q.lower()
  figures=list(map(int,re.findall(r'\d+',re.sub(r'"[^"]*"','',q))))
  def emit(key,v,explain,sub=None):
   k=d[key]
   assert re.search(r'\b'+k+r'\b',q,re.I),(k,q)
   if sub:
    idx,leaf=sub
    a=args.setdefault(k,[])
    if len(a)==idx:a.append({})
    assert leaf not in a[idx]
    a[idx][leaf]=v
    path=f'{k}[{idx}].{leaf}'
   else:
    assert k not in args,(q,r)
    args[k]=v;path=k
   evidence[path]=q
   ops[path]=explain+'. The API stores the supplied value and does no calculation.'
  def case(k,v,why):
   if 'lowercase' in n:emit(k,v.lower(),why+', then lowercase')
   elif 'uppercase' in n:emit(k,v.upper(),why+', then uppercase')
   else:emit(k,v,why+' verbatim')
  if 'unchanged' in n and ' U' in n and ('sum of fees' in n or 'plus' in n):
   a,b,c=figures
   emit('U',quoted[0],'Copy first line identifier',(0,'ref'))
   emit('U',a+b,f'Add the first line fees {a} + {b}',(0,'amount'))
   emit('U',quoted[1],'Copy second line identifier',(1,'ref'))
   emit('U',c,'Copy unchanged second fee',(1,'amount'))
  elif 'B' in n:
   yes=bool(re.search(r'\b(true|enable[d]?|on)\b',n.replace(' on this obj','')))
   no=bool(re.search(r'\b(false|disable[d]?|off)\b',n))
   assert yes!=no,q
   emit('B',yes,'Enter literal boolean' if 'true' in n or 'false' in n else 'Map notification instruction to boolean')
  elif 'S' in n:
   if quoted:
    setting,=quoted
    method='Copy literal setting code'
   else:
    mapping={'internal':r'staff','public':'everyone','private':'owner','cost_asc':'cheapest first|cheapest to priciest|cheapest charge first|lowest price|least expensive','cost_desc':'priciest charge first|highest price|most expensive first|priciest to cheapest','date_asc':'earliest first|earliest date first|earliest to latest','date_desc':'latest first|latest date first|latest to earliest','urgent':'immediately|right now|action now|right away','routine':'next (regular|normal|standard)','defer':'no deadline|back burner|indefinitely'}
    possibilities=[k for k,v in mapping.items() if re.search(v,lower)]
    assert len(possibilities)==1,(q,possibilities)
    setting,=possibilities
    method='Map instruction to '+setting+' using the setting descriptions'
   assert setting in r['tool']['parameters'][d['S']]['enum']
   emit('S',setting,method)
  elif 'D' in n:
   value,=quoted
   dt=datetime.strptime(value,'%B %d, %Y')
   fmt={'DD/MM/YYYY':'%d/%m/%Y','MM/DD/YYYY':'%m/%d/%Y','YYYY-MM-DD':'%Y-%m-%d','YYYYMMDD':'%Y%m%d'}
   dest=next((f for f in fmt if f in q),None)
   if dest:emit('D',dt.strftime(fmt[dest]),'Reformat date as '+dest)
   else:
    assert re.search(r'exact|originally|source text',n),q
    emit('D',value,'Copy date text verbatim')
  elif 'F' in n:
   if 'T' in n:
    ref,note=quoted[::-1] if n.startswith('my T') else quoted
    emit('F',ref,'Copy the specified identifier')
    if re.search(r'copy|set T',n):emit('T',note,'Copy the specified note verbatim')
    else:assert re.search('leave|skip',n),q
   elif 'no spaces' in n:
    if n.startswith('set F'):a,sep,b=quoted
    else:a,b,sep=quoted
    if ' ' in a+b: amb.append('No spaces may refer to the separator or also to existing spaces in the identifiers. I retained internal spaces.')
    emit('F',a+sep+b,'Join the two identifiers in order with '+repr(sep)+' and no added spaces')
   else:
    value,=quoted
    case('F',value,'Copy reference')
  elif 'T' in n:
   if ' name' in n:
    rnames=re.findall(r'\b'+disj(roles)+r'\b',lower)
    assert len(rnames)==3,rnames
    vals=re.findall(r'\b(?:Cleo|Sam|Leo|Maya|Noor|Zain|Finn|Jules|Inez|Nora|Pia|Bruno)\b',q,re.I)
    assert len(vals)==2,vals
    value=vals[rnames[:2].index(rnames[2])]
    if value.islower() and 'lowercase' not in n and 'uppercase' not in n:
     amb.append(f'{d["T"]} names the {rnames[2]} as "{value}" with a lowercase initial. No capitalization is specified. I preserved the spelling shown, though "{value.title()}" is a possible intended proper name.')
    case('T',value,'Select the name of the '+rnames[2])
   elif quoted:
    assert len(quoted)==2,q
    oldfirst=n.startswith(('replace the obsolete','old wording'))
    emit('T',quoted[int(oldfirst)],'Copy the current text verbatim and disregard outdated text')
   else:
    assert re.search('decimal|two places',n),q
    if 'owes' in n:
     rs=re.findall(r'\b'+disj(roles)+r'\b',lower)
     assert len(rs)==3,q
     a=figures[rs[:2].index(rs[2])]
     v=a-figures[-1];why=f'Select the {rs[2]} balance and subtract one credit ({a} - {figures[-1]})'
    elif 'credit' in n:
     if n.startswith(('one credit','there is a credit')):c,a,b=figures
     else:a,b,c=figures
     v=a+b-c;why=f'Sum charges and deduct one credit ({a} + {b} - {c})'
    elif 'per unit' in n or 'units at' in n:
     if n.startswith('a fee'):fee,base,count=figures
     elif n.startswith('we need'):count,base,fee=figures
     else:count,fee,base=figures
     if 'entire order' in n:
      v=count*fee+base;why=f'Apply the flat charge once ({count} × {fee} + {base})'
     else:
      v=count*(fee+base);why=f'Apply both charges per unit ({count} × ({fee} + {base}))'
    elif len(figures)==1:
     v,=figures;why='Use the given fee'
    else:
     a,b=figures;v=a+b;why=f'Add charges ({a} + {b})'
    emit('T',f'{v:.2f}',why+', then format as text with two decimal places and no currency symbol')
  else:
   assert 'N' in n,q
   if ' cm' in n:
    a,=figures
    emit('N',a/100,'Convert centimeters to meters by dividing by 100')
   elif ' rate' in n or 'scale' in n:
    a=int(re.search(r'(\d+)%',q).group(1))
    frac=bool(re.search(r'unit interval|fraction of one|proportion of one|0 to 1\b|zero to one',lower))
    points=bool(re.search(r'points|without the percent sign|0 to 100|zero to 100',lower))
    assert frac!=points,q
    emit('N',a/100 if frac else a,'Divide percent by 100 for unit interval' if frac else 'Keep the percentage in points on a 0 to 100 scale')
   elif '%' in n:
    a,b=figures
    emit('N',a*b/100,f'Compute only the requested percentage amount ({a} × {b} / 100)')
   elif 'refund' in n or 'went back' in n:
    a,b=figures[::-1] if n.startswith('refund of') else figures
    before=bool(re.search(r'before|pre-refund|what we billed',n))
    after=bool(re.search(r'after|post-refund|what we kept',n))
    assert before!=after,q
    emit('N',a if before else a-b,'Select the original amount before refund' if before else f'Deduct refund from original charge ({a} - {b})')
   elif 'minimum' in n:
    a,b=figures
    emit('N',max(a,b),f'Apply the minimum payable by taking the greater of {a} and {b}')
   elif 'share' in n or 'split' in n:
    a,b=figures[::-1] if n.startswith(('there are','group of')) else figures
    assert a%b==0,q
    emit('N',a//b,f'Divide total by number of people ({a} / {b})')
   elif 'increase' in n or 'difference' in n:
    a,b=figures[::-1] if n.startswith('the new') else figures
    assert b>a,q
    emit('N',b-a,f'Subtract previous charge from new charge ({b} - {a})')
   elif 'another record' in n or 'count' in n:
    if len(figures)==3:assert figures[0]==figures[1],q
    v=figures[0] if 'belong' in n else figures[1]
    emit('N',v,'Select current local count, excluding unrelated or previous counts')
   elif 'units' in n:
    a,b=figures
    emit('N',a*b,f'Multiply unit cost and quantity ({a} × {b})')
   elif 'total' in n:
    a,b=figures
    emit('N',a+b,f'Add the charges ({a} + {b})')
   else:raise ValueError(q)
 return dict(id=r['id'],arguments=args,field_evidence=evidence,operation_hypotheses=ops,ambiguities=amb)

def compact(r):
 d=schema(r)
 q=clean(r['query'])
 q=re.sub(r'(?i)\b(?:on |for )?this OBJ\b','',q)
 q=re.sub(r'(?i)\b(?:please|could you|can you|would you)\b','',q)
 q=re.sub(r'\b'+disj(d.values())+r'\b',lambda m: {v:k for k,v in d.items()}[m[0]],q)
 q=re.sub(r'\s+,','',q)
 q=re.sub(' +',' ',q)
 return q.strip()
def display(i,j):
 for b,v in list(samples.items())[i:j]:
  print(b[5:8])
  for r in v:print(compact(r))

def flatten(a,prefix=''):
 if type(a)==dict:
  for k,v in a.items():yield from flatten(v,prefix+'.'+k if prefix else k)
 elif type(a)==list:
  for i,v in enumerate(a):yield from flatten(v,f'{prefix}[{i}]')
 else:yield prefix,a
def check(r,o):
 d=schema(r)
 assert o['id']==r['id'] and set(o)==set('id arguments field_evidence operation_hypotheses ambiguities'.split())
 ev=o['field_evidence'];ops=o['operation_hypotheses'];args=o['arguments']
 assert ev and set(ev)==set(dict(flatten(args)))==set(ops)
 assert all(s in r['query'] for s in ev.values())
 assert list(dict.fromkeys(ev.values()))==list(segments(r))
 assert all('API' in s for s in ops.values())
 assert isinstance(o['ambiguities'],list)
 for k,v in args.items():
  desc=r['tool']['parameters'][k]
  assert type(v) in {'array':(list,),'string':(str,),'boolean':(bool,),'number':(int,float)}[desc['type']]
  if 'enum' in desc:assert v in desc['enum']
  if k==d['U']:
   q=ev[k+'[0].ref']
   assert len(v)==2
   assert all(set(a)==set(desc['items']['required']) for a in v)
   assert [a['ref'] for a in v]==re.findall(r'"([^"]+)"',q)
   nums=list(map(int,re.findall(r'\d+',re.sub(r'"[^"]*"','',q))))
   assert [a['amount'] for a in v]==[sum(nums[:2]),nums[-1]]
   continue
  q=ev[k]
  quoted=re.findall(r'"([^"]+)"',q)
  low=q.lower()
  nums=list(map(int,re.findall(r'\d+',re.sub(r'"[^"]*"','',q))))
  if k==d['D']:
   raw,=quoted
   dt=datetime.strptime(raw,'%B %d, %Y')
   if 'YYYY' in q:
    fmt=re.search('([YMD/-]{8,10})',q)[1]
    assert fmt.replace('YYYY',str(dt.year)).replace('MM',str(dt.month).zfill(2)).replace('DD',str(dt.day).zfill(2))==v
   else:assert raw==v
  if k==d['B']:
   assert (re.search(r'\b(false|disabled?|off)\b',low) is None)==v
  if k==d['S']:
   if quoted:assert [v]==quoted
   elif 'cost_' in v:
    assert v==('cost_asc' if re.search('cheapest|least expensive|lowest',low) and 'priciest to cheapest' not in low else 'cost_desc')
   elif 'date_' in v:
    assert v==('date_asc' if re.search('earliest',low) and 'latest to earliest' not in low else 'date_desc')
   else:assert re.search(dict(internal='staff',private='owner',public='everyone',defer='deadline|back burner|wait',routine='next',urgent='immediately|right away|now')[v],low)
  if k==d['F']:
   if len(quoted)==3:
    long=[a for a in quoted if len(a)>1]
    char,=[a for a in quoted if len(a)==1]
    assert v==char.join(long)
   else:
    x=min(quoted,key=len)
    assert v==(x.upper() if 'uppercase' in q else x.lower() if 'lowercase' in q else x)
  if k==d['T']:
   if quoted:assert v==max(quoted,key=len),(v,q)
   elif 'name' in low:
    who=re.search(r"(?:name of (?:the|our) (\w+)|(\w+)'s (?:exact|full) name)",q,re.I)
    job=who[1] or who[2]
    person=re.search(r'(\w+) is (?:the|our) '+job+r'\b|\b'+job+r' is (?:named )?(\w+)',q,re.I)
    val=person[1] or person[2]
    assert v==(val.upper() if 'uppercase' in q else val.lower() if 'lowercase' in q else val)
   else:
    assert re.fullmatch(r'\d+\.00',v),v
    if 'owes' in low:
     role=re.search(r"(\w+)'s (?:bill|balance)|what the (\w+) owes",low)
     base=int(re.search((role[1] or role[2])+r' owes (\d+)',low)[1])
     expected=base-nums[-1]
    elif 'credit' in low:
     credit=int(next(g for g in re.search(r'credit (?:of )?(\d+)|(\d+) credit',low).groups() if g))
     expected=sum(nums)-2*credit
    elif 'units' in low:
     count=int(re.search(r'(\d+) units',low)[1])
     fixed=int(re.search(r'(\d+) for the entire order',low)[1]) if 'entire order' in low else 0
     expected=(sum(nums)-count-fixed)*count+fixed
    else:expected=sum(nums)
    assert float(v)==expected,(q,v,expected)
  if k==d['N']:
   if ' cm' in q:expected=nums[0]/100
   elif '%' in q:
    percent=int(re.search(r'(\d+)%',q)[1])
    if re.search('tax|off|fee is',low):expected=percent*(sum(nums)-percent)/100
    elif re.search('100|hundred|without the percent',low):expected=percent
    else:expected=percent/100
   elif 'minimum' in low:expected=max(nums)
   elif re.search('split|evenly|equally',low):
    count=int(re.search(r'(\d+) (?:people|of us)|group of (\d+)',low)[1] or nums[0])
    expected=(sum(nums)-count)/count
   elif re.search('increase|difference',low):expected=max(nums)-min(nums)
   elif 'went back' in low or 'refund' in low:
    refund=int(next(g for g in re.search(r'refund (?:was |of )?(\d+)|(\d+) went back',low).groups() if g))
    expected=sum(nums)-refund*(2 if re.search(r'post-|after|kept',low) else 1)
   elif re.search('count|another record',low):
    expected=nums[-1] if re.search('actual count|local count|current count',low) else nums[0]
   elif 'units' in low:expected=math.prod(nums)
   elif 'total' in low:expected=sum(nums)
   else:raise ValueError(q)
   assert v==expected,(q,v,expected)

if __name__=='__main__':
 root=Path("reviews/b")
 ids=set()
 sample_ids={k:[r['id'] for r in v] for k,v in samples.items()}
 inspected={norm(q) for v in samples.values() for r in v for q in segments(r)}
 reps={norm(q):(r['id'],q) for r in rows for q in segments(r)}
 supplemental=[reps[n][0] for n in sorted(set(reps)-inspected)]
 flagged=[]
 leaves=0
 for filename,part in batches.items():
  out=[]
  for r in part:
   o=solve(r)
   check(r,o)
   assert r['id'] not in ids
   ids.add(r['id'])
   leaves+=len(o['field_evidence'])
   if o['ambiguities']:flagged.append(o['id'])
   out.append(o)
  target=root/filename
  target.write_bytes(''.join(json.dumps(o,ensure_ascii=False,separators=(',',':'))+'\n' for o in out).encode('utf-8'))
  readback=[json.loads(line) for line in target.read_text(encoding='utf-8').splitlines()]
  assert readback==out and [o['id'] for o in readback]==[r['id'] for r in part]
 assert ids=={r['id'] for r in rows}
 assert set(p.name for p in root.glob("batch*.jsonl"))==set(batches)
 log={'reviewer':'b','source':'blind/b/batch*.jsonl','batch_count':len(batches),'row_count':len(rows),'unique_ids':len(ids),'leaf_count':leaves,
 'sample_rule':'First max(5, ceil(batch size / 10)) rows in each file, in source order.',
 'sample_count':sum(map(len,samples.values())),'sample_ids':sample_ids,
 'normalized_constructions':len(reps),'constructions_in_sample':len(inspected),
 'supplemental_construction_examples':supplemental,'flagged_ids':flagged,
 'methods':[
 'Examined visible tool definitions. Used parameter descriptions, types and enums to resolve aliases. The tool updates requested values only and has no documented calculation feature.',
 'Read the required batch samples as compact English requests in original order, retaining quoted text, numerical inputs, constraints and relevant roles. Replaced schema aliases and omitted routine context and courtesy phrases. In this display only, a generic noun may also be shown as a field abbreviation.',
 'Inspected distinct normalized sentence forms and instruction groupings. Read source examples for remaining normalized instruction forms outside the batch samples. Supplemental IDs identify these examples in normalized order.',
 'Solved each request by parsing quoted strings and grouping sentences with the directions they support. Used source spelling, role binding, explicit units, requested formatting and scope. Identifiers and frequencies were not used to infer answers.',
 'Checked every result against its schema, verified leaf coverage and verbatim evidence in the request, and rechecked operations with additional source-based tests. Confirmed UTF-8 round trip, file coverage, unique IDs and within-file order. Array evidence uses zero-based bracket indices.',
 ],
 'limitations':['Repeated instructions were solved programmatically. Context review covered the listed samples and representative constructions, not a separate manual rereading of every row. The verification logic shares some parsing assumptions with the solver.',
 'Where the targeted proper name starts with a lowercase letter without an explicit capitalization instruction, the supplied spelling is preserved and flagged for review.'],
 'display_aliases':kinds}
 (root/'REVIEW_LOG.json').write_bytes((json.dumps(log,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
 print({k:v for k,v in log.items() if isinstance(v,int)},'flagged',len(flagged))

