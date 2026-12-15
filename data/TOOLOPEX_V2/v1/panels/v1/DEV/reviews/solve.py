from extra import *
from datetime import datetime
# Rules group one or more sentences into one requested update or a pair of linked updates.
heads={
 'For reference':('reference',2),'The reference is':('reference',3),
 'Join @':('cap_join',2),'For the printed caption, place':('cap_join',2),
 'Contact alerts':('email',2),'For this job, set email':('email',1),
 'Build the reference':('ref_join',2),'Set the reference to':('ref_join',1),
 'The independent charges':('sum',2),'Set the numeric entry to the sum':('sum',1),
 'Caption required':('price',2),'Print the fee':('price',2),
 'Date received':('date',3),'A date of':('date',2),
 'The fee is':('minimum',2),'Enter the final charge':('minimum',2),
 'For # units at':('discount',2),'The price is':('discount',2),
 'For the job, set read':('read',1),'Give staff':('read',1),'Allow everyone':('read',1),
 'For this job, restrict':('read',1),'Set read access':('read',1),
 'The length is':('meters',2),'Set the numeric entry to the length':('meters',1),
 'With #':('subtract',1),'The first measurement':('subtract',2),
 'The current reference':('replace',2),'Retire @':('replace',2),
 'Save the reference as':('suggest',3),'Copy @':('suggest',3),
 'For contact':('role',2),'The role is NAME,':('role',1),'The role is NAME and':('assign',2),
 'For the #% rate':('rate',1),'The rate is':('rate',2),
 'Original charge':('refund',2),'For the original charge':('refund',1),
 'Print this caption':('caption',1),'Set the printed caption to the complete':('caption',1),
 'NAME serves':('staff',3),'Contact to list':('staff',2),
 'Set the ordered itemized':('bill',3),'Update the itemized':('bill',1),
 'Enter the count':('count',2),'The requested count':('count',3),
 'Charges are':('cap_total',2),'Set the printed caption to the total':('cap_total',1),
 'For # units priced':('multiply',1),'There are':('multiply',2),
 'Names for this handoff':('assign',2)
}
def clauses(q):
 ss=sentences(q)
 while ss:
  first=norm(ss[0])
  [(kind,n)]=[v for k,v in heads.items() if first.startswith(k)]
  assert len(ss)>=n
  yield kind,' '.join(ss[:n])
  ss=ss[n:]
def schema(t):
 d={v['description'].split()[0]:k for k,v in t['parameters'].items()}
 assert set(d)==set("Printed Ordered Single Whether Date Name Reference Read".split())
 return d
def lower_upper(x,c):
 return x.upper() if c=='uppercase' else x.lower()
def solve(row):
 t=row['tool']
 keys=schema(t)
 args,ev,op={}, {}, {}
 problems=[]
 def record(path,source,operation):
  assert path not in ev and source and source in row['query']
  ev[path]=source
  op[path]={'operation':operation,'api_computes':False}
 def add(field,value,operation,src=None):
  key=keys[field]
  assert key not in args
  args[key]=value
  record(key,src or s,operation)
 def number(value,operation):
  add('Single',value,operation)
 def money(value,operation):
  add('Printed',f'{value:.2f}',operation+' Format as bare text with two decimal places.')
 for kind,s in clauses(row['query']):
  qq=re.findall(r'"([^"]+)"',s)
  nums=list(map(int,re.findall(r'\d+',re.sub(r'"[^"]+"','',s))))
  rr=re.findall(roles,s)
  nn=re.findall(name,re.sub(r'"[^"]+"','',s))
  cc=re.findall(r'\b(?:uppercase|lowercase)\b',s)
  if kind=='reference':
   [ref]=qq
   [c]=cc
   if 'verbatim' in s:
    add('Reference',ref,'Copy the reference verbatim. Ignore the optional conversion.')
   else:
    assert 'converted' in s
    add('Reference',lower_upper(ref,c),'Convert all letters in the reference to '+c+'.')
  elif kind=='cap_join':
   a,b,sep=qq
   both='both codes' in s
   assert both or 'first code only' in s
   assert len(sep)==1
   add('Printed',a.upper()+sep+(b.upper() if both else b),('Uppercase both codes.' if both else 'Uppercase only the first code, keeping the second intact.')+f' Join them in order with one "{sep}" and no spaces.')
  elif kind=='email':
   [on]=re.findall(r'\b(on|off)\.',s)
   add('Whether',on=='on',f'Map email {on} to the corresponding boolean.')
  elif kind=='ref_join':
   if s.startswith('Build'):a,sep,b=qq
   else:a,b,sep=qq
   assert len(sep)==1
   add('Reference',a+sep+b,f'Join both unchanged codes in stated order with one "{sep}" and no spaces.')
  elif kind in ('sum','cap_total'):
   a,b=nums
   (number if kind=='sum' else money)(a+b,f'Add {a} and {b}.')
  elif kind=='price':
   [a]=nums
   money(a,'Take the stated charge.')
  elif kind=='date':
   [raw]=qq
   [fmt]=re.findall(r'YYYY-MM-DD|YYYYMMDD|MM/DD/YYYY|DD/MM/YYYY',s)
   if 'source text' in s or 'untouched' in s:
    add('Date',raw,'Copy the original date text verbatim.')
   else:
    assert 'Enter the restyled' in s or 'Use the conversion' in s
    date=datetime.strptime(raw,'%B %d, %Y')
    actual=date.strftime(fmt.replace('YYYY','%Y').replace('MM','%m').replace('DD','%d'))
    add('Date',actual,f'Parse the written date and reformat as {fmt}.')
  elif kind=='minimum':
   fee,minimum=nums
   number(max(fee,minimum),f'Compare the fee {fee} with the minimum {minimum} and select the larger amount.')
  elif kind=='discount':
   if s.startswith('For '):count,price,discount=nums
   else:price,discount,count=nums
   assert price>=discount and count>=1
   if 'once to the entire bill' in s:
    money(count*price-discount,f'Compute {count} x {price} and subtract {discount} once.')
   else:
    assert 'discount per unit' in s or 'discount to each unit' in s
    money(count*(price-discount),f'Apply the discount to each unit and compute {count} x ({price} - {discount}).')
  elif kind=='read':
   [target]=re.findall(r'\b(staff|owner|everyone|anyone)\b',s)
   target={'everyone':'anyone'}.get(target,target)
   spec=t['parameters'][keys['Read']]
   [entry]=[part.strip() for part in spec['description'].split('.') if ' means ' in part and target in part]
   val=entry.split()[0]
   assert val in spec['enum']
   add('Read',val,f'Use the tool definition to select the access code. {entry}.')
  elif kind=='meters':
   [cm]=nums
   number(cm/100,f'Convert {cm} centimeters to meters by dividing by 100.')
  elif kind=='subtract':
   a,b=nums
   if 'second minus first' in s:a,b=b,a
   else:assert 'first minus second' in s
   number(a-b,f'Compute the signed difference {a} - {b}.')
  elif kind=='replace':
   old,new=qq if s.startswith('Retire') else qq[::-1]
   assert old!=new
   add('Reference',new,'Select the current replacement and copy it exactly, excluding the obsolete code.')
  elif kind=='suggest':
   [ref]=qq
   [person]=nn
   update='Enter that contact name' in s
   assert update or 'Leave the existing contact unchanged' in s
   add('Reference',ref,'Copy the given reference.'+('' if update else ' Omit the unchanged contact.'),s.split('. ')[0]+'.' if update else s)
   if update:add('Name',person,'Use the suggested name as requested.',s.split('. ',1)[1])
  elif kind in ('role','assign','staff'):
   assert len(rr) in (3,4) and len(nn)==2
   asks_first=s.startswith(('For contact','Contact to'))
   if asks_first:rr=rr[1:]+rr[:1]
   roles_map=dict(zip(rr[:2],nn))
   assert len(roles_map)==2
   spec=t['parameters'][keys['Name']]['description']
   assert all(role in spec for role in roles_map)
   targets=rr[2:]
   if kind=='staff':
    [c]=cc
    [role]=targets
    add('Name',lower_upper(roles_map[role],c),f'Select the {role} name and convert all its letters to {c}.')
   elif len(targets)==1:
    [role]=targets
    add('Name',roles_map[role],f'Select the name identified as the {role}, preserving its spelling.')
   else:
    fields=re.findall(r'\b(contact|caption)\b',s)
    assert set(fields)=={'contact','caption'} and len(fields)==2 and set(targets)==set(roles_map)
    for field,role in zip(fields,targets):
     add({'contact':'Name','caption':'Printed'}[field],roles_map[role],f'Assign the {role} name to the {field}.')
  elif kind=='rate':
   if 'fraction of one' in s:
    [points]=nums
    number(points/100,f'Divide {points} percent by 100 to obtain the fraction.')
   else:
    points,base=nums
    assert base==100
    number(points,'Use the given percentage as points out of 100, with no scaling.')
  elif kind=='refund':
   amount,refund=nums
   assert 0<refund<amount
   if 'before the refund' in s:number(amount,'Select the original charge before the refund.')
   else:
    assert 'after the refund' in s
    number(amount-refund,f'Subtract the refund {refund} from the original charge {amount}.')
  elif kind=='caption':
   [caption]=qq
   add('Printed',caption,'Copy all text inside the quotes exactly, including spacing and punctuation.')
  elif kind=='bill':
   first,second=qq
   a,b,c=nums
   assert first!=second
   key=keys['Ordered']
   assert key not in args
   args[key]=[dict(line=first,cost=a+b),dict(line=second,cost=c)]
   chunks=s.split('. ',2)[1:] if s.startswith('Set') else s.split(': ',1)[1].split(', then ')
   assert len(chunks)==2
   for j,part in enumerate(chunks):
    record(f'{key}[{j}].line',part,f'Copy the identifier for line {j+1} in the requested order.')
    record(f'{key}[{j}].cost',part,f'Add the two fees {a} and {b} for line 1.' if not j else 'Keep the stated second cost unchanged.')
  elif kind=='count':
   a,b=nums
   number(a,'Select the requested count, ignoring the other job.')
  elif kind=='multiply':
   count,p=nums
   number(count*p,f'Multiply {count} units by {p} per unit.')
  else:raise ValueError(kind)
 assert args
 return dict(id=row['id'],arguments=args,field_evidence=ev,operation_hypotheses=op,ambiguities=problems)
if __name__=='__main__':
 seen={}
 for i,r in enumerate(rows):
  try:
   out=solve(r)
   for kind,s in clauses(r['query']):seen.setdefault(norm(s),(i,s))
  except Exception:
   print(i,ascii(r['query']))
   raise
 print(len(seen))
 for i,s in seen.values():
  if i not in samples:print(i,ascii(s))
