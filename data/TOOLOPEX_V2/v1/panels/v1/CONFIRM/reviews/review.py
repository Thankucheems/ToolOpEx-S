from read import *
from datetime import datetime
from decimal import Decimal
prefix=re.compile(r'(?:I am writing in connection with inquiry [A-Za-z]+-\d+/[A-Za-z]|My earlier correspondence has tracking number [A-Za-z]+-\d+/[A-Za-z]|I was directed here by the team at counter \d+|I have a correction to the [a-z ]+ listed on page \d+ of my statement)\. ')
rules=[]
def rule(f, *patterns):
 for p in patterns:rules.append((f,re.compile(p+r'(?= |$)')))
def single(tag,func,operation,compute=False):
 def do(add,access,*groups):
  add(tag,func(*groups),operation,compute)
 return do
rule(single('Whether',lambda s:s=='on','Encode the requested notification state as a Boolean.'),
 r'Regarding this [a-z ]+, set the contact’s email notification to (on|off)\.',
 r'For the contact on the [a-z ]+, I would like email notification switched (on|off)\.')
def readaccess(kind):
 def do(add,access):
  add('Read',access[kind],f'Look up the schema code for {kind}.',True)
 return do
rule(readaccess('staff only'),r'Please set read access for this [a-z ]+ to staff only\.',r'For the [a-z ]+, could you restrict read access to staff only\?')
rule(readaccess('the owner alone'),r'For the [a-z ]+, could you make read access available only to the owner\?',r'For the [a-z ]+, restrict who can read it to the owner alone\.')
rule(readaccess('everyone'),r'Please make read access for this [a-z ]+ available to everyone\.',r'Could anyone have read access to the [a-z ]+\? Please update the access setting accordingly\.')
def when(add,access,d,tgt,mode):
 if mode=='original':
  add('Date',d,'Copy the date text verbatim.')
 else:
  date=datetime.strptime(d,'%B %d, %Y')
  fmt=tgt.replace('YYYY','%Y').replace('MM','%m').replace('DD','%d')
  add('Date',date.strftime(fmt),f'Parse English month, day and year and format as {tgt}.',True)
rule(when,r'The date is "([^"]+)" and it can be converted to ([YMD/-]+)\. Please put the (original|converted) text in the date field\.')
rule(lambda a,x,m,d,f:when(a,x,d,f,m),r'Could you enter the (original|converted) text for "([^"]+)" in the date field\? Conversion to ([YMD/-]+) is available\.')
rule(single('Reference',str,'Copy the replacement identifier exactly.'),
 r'The old identifier "[^"]+" is obsolete\. Could you save "([^"]+)" exactly as the reference\?',
 r'The identifier "[^"]+" is no longer current\. Save "([^"]+)" as the reference exactly as written\.')
def conv(s,mode):
 return {'lowercase':str.lower,'uppercase':str.upper}[mode](s)
def refcase(add,access,ref,mode,want):
 if want=='verbatim': add('Reference',ref,'Copy the mixed reference verbatim.')
 else: add('Reference',conv(ref,mode),f'Convert the entire reference to {mode}.', True)
rule(refcase,r'The mixed reference is "([^"]+)", and conversion to (uppercase|lowercase) is available\. Please save its (converted|verbatim) form as the reference\.',
 r'For the reference "([^"]+)", you can convert it to (uppercase|lowercase)\. Would you save the (converted|verbatim) version as the reference\?')
rule(single('Reference',lambda x,y,sep:x+sep+y,'Join both references in order with the specified delimiter.',True),
 r'For the reference, take "([^"]+)" first and "([^"]+)" second\. Join them with one "(.)" and no spaces\.',
 r'For the reference, join "([^"]+)" and then "([^"]+)" using exactly one "(.)" between the codes, without spaces\.')
def suggest(add,access,name,action,ref):
 add('Reference',ref,'Copy the specified reference verbatim.')
 if action.startswith('enter'): add('Name',name,'Copy the suggested name as explicitly requested.')
rule(suggest,r'I suggest ([A-Za-z ]+) for the contact\. Please (enter that contact name|leave the existing contact unchanged) and copy "([^"]+)" as the reference\.')
rule(lambda a,x,r,n,c:suggest(a,x,n,c,r),r'The reference should be "([^"]+)" exactly\. Although I suggested ([A-Za-z ]+) as contact, please (enter that contact name|leave the existing contact unchanged)\.')
def bind(add,access,r1,n1,r2,n2,role,caption=None,mode=None):
 mapping={r1:n1,r2:n2}
 assert len(mapping)==2
 if mode:add('Name',conv(mapping[role],mode),f'Select the {role} and convert the full name to {mode}.',True)
 else:add('Name',mapping[role],f'Select the {role} and copy the exact name.')
 if caption:
  assert role!=caption
  add('Printed',mapping[caption],f'Select the {caption} and copy the exact name.')
rule(bind,
 r'Our (\w+) is (\w+ \w+), while our (\w+) is (\w+ \w+)\. Could the contact be the exact name of the (\w+)\?',
 r'For our (\w+), the name is (\w+ \w+)\. for our (\w+), it is (\w+ \w+)\. The contact should be the (\w+)’s exact name\.',
 r'Our (\w+) is (\w+ \w+), and our (\w+) is (\w+ \w+)\. Could you set the exact name of the (\w+) as contact and the (\w+) as caption\?',
 r'The (\w+) is (\w+ \w+) and the (\w+) is (\w+ \w+)\. Please use the exact name of the (\w+) as contact and the (\w+) as caption\.')
rule(lambda a,x,m,r,r1,n1,r2,n2:bind(a,x,r1,n1,r2,n2,r,mode=m),r'Please make the contact the (uppercase|lowercase) full name of our (\w+)\. The (\w+) is (\w+ \w+), and the (\w+) is (\w+ \w+)\.')
rule(lambda a,x,n1,r1,n2,r2,r,m:bind(a,x,r1,n1,r2,n2,r,mode=m),r'For our order, (\w+ \w+) is the (\w+), while (\w+ \w+) is the (\w+)\. Set the contact to the (\w+)’s full name using (uppercase|lowercase)\.')
rule(single('Printed',str,'Copy the full quoted caption exactly, including spacing and punctuation.'),
 r'Please preserve the complete caption "([^"]+)" exactly as printed\.',
 r'Could you set the printed caption to the entire string "([^"]+)" without changing it\?')
def accesscaption(add,access,kind,alt,want,code):
 assert alt in access.values()
 if want.startswith('supplied'):
  s,task=alt,'Copy the supplied alternative access code'
 else: s,task=access[kind],f'Look up the schema code for {kind}'
 add('Printed',s+'/'+code,task+' and append a slash and the quoted identifier.',True)
rule(accesscaption,
 r'The access intent is (.+?), and "([^"]+)" is the supplied alternative code\. Make the printed caption the (supplied alternative access code|read access code generated for that intent) followed by a slash and "([^"]+)", without spaces\.',
 r'The intended audience is (.+?), and the supplied alternative access code is "([^"]+)"\. For the printed caption, use the (supplied alternative access code|read access code generated for that intent) followed by a slash and "([^"]+)", with no spaces\.')
def codes(add,access,c1,c2,sep,what):
 add('Printed',c1.lower()+sep+(c2.lower() if what=='both codes' else c2),f'Lowercase {what} and join in order with the indicated delimiter.',True)
rule(codes,
 r'Please make the printed caption from "([^"]+)" followed by "([^"]+)", with exactly one "(.)" between them and no spaces\. Lowercase (the first code alone|both codes) fully and leave the rest intact\.',
 r'For the printed caption, join "([^"]+)" and then "([^"]+)" with exactly one "(.)" and no spaces\. Please lowercase (the first code alone|both codes) fully, leaving the rest intact\.')
rule(single('Printed',lambda x:f'{int(x):.2f}','Format the supplied fee as text with two decimal places.',True),
 r'Could the printed caption be the fee (\d+) as a bare number with exactly two places after the decimal point\?',
 r'The printed caption should contain the fee of (\d+) as a bare number formatted to exactly two decimal places\.')
rule(single('Printed',lambda x,y:f'{int(x)+int(y):.2f}','Add the charges and format as text with two decimal places.',True),
 r'The printed caption needs a bare number with exactly two decimal places representing the combined charges of (\d+) and (\d+)\.',
 r'The charges are (\d+) and (\d+)\. Could the printed caption show their total as a bare number with exactly two places after the decimal point\?')
def length(add,access,x,y,u):
 if u=='meters':
  cm=(int(x)-int(y))*100
  task='Subtract lengths in meters, convert the remainder to centimeters'
 else:
  cm=int(x)*100-int(y)
  task='Convert meters to centimeters, subtract the reduction in centimeters'
 add('Printed',f'{cm:.2f}',task+' and format as text with two decimal places.',True)
rule(length,
 r'Please set the printed caption to the remaining length of the [a-z ]+ in centimeters, as a bare number with exactly two decimal places\. Its original length is (\d+) meters, reduced by (\d+) (meters|centimeters)\.',
 r'The [a-z ]+ was originally (\d+) meters long\. Reduce it by (\d+) (meters|centimeters) and show the remaining length in centimeters as a bare number with exactly two decimal places in the printed caption\.')

rule(single('Single',lambda x,y:int(x)+int(y),'Add the two charges.',True),
 r'Please put the total of the two independent charges (\d+) and (\d+) in the numeric entry\.',
 r'The charges (\d+) and (\d+) are separate\. Could you enter their combined total in the numeric entry\?')
rule(single('Single',lambda x,y:int(x)*int(y),'Multiply unit cost by quantity.',True),
 r'At (\d+) each, the (\d+) units have a total cost that should go in the numeric entry\.',
 r'The order is for (\d+) units, each costing (\d+)\. Enter their total cost as the numeric entry\.')
rule(single('Single',lambda x,y:max(int(x),int(y)),'Take the greater of the fee and the minimum.',True),
 r'A minimum charge of (\d+) applies to the (\d+) fee\. Enter the larger amount as the final charge in the numeric entry\.',
 r'Could the numeric entry show the final charge\? The fee is (\d+), the minimum is (\d+), and the larger amount applies\.')
rule(single('Single',lambda x:int(x)/100,'Convert centimeters to meters by dividing by 100.',True),
 r'Our [a-z ]+ measures (\d+) cm\. I need its length expressed in meters in the numeric entry\.',
 r'In the numeric entry, record the length in meters of the [a-z ]+, which measures (\d+) cm\.')
rule(single('Single',int,'Select this order’s requested count unchanged.'),
 r'For this order the requested count is (\d+)\. \d+ refers to a different job\. Set the numeric entry to this order’s count\.',
 r'The other job has a count of \d+\. For this one, could you set the numeric entry to the requested count (\d+)\?')
def rate(add,access,x,mode):
 if mode.startswith('fraction'):add('Single',int(x)/100,'Divide the percentage by 100 to express the rate as a fraction of one.',True)
 else:add('Single',int(x),'Use the percentage number unchanged as points out of 100.')
rule(rate,r'At a rate of (\d+)%, the numeric entry should represent the rate as a (fraction of one|number of points out of 100)\.',
 r'There is a rate of (\d+)% on this order\. For the numeric entry, represent it as a (fraction of one|number of points out of 100)\.')
def refund(add,access,x,y,mode):
 assert 0<int(y)<int(x)
 if mode=='before':add('Single',int(x),'Copy the original charge before the refund.')
 else:add('Single',int(x)-int(y),'Subtract the refund from the original charge.',True)
rule(refund,r'The original charge was (\d+), with a partial refund of (\d+)\. Please put the amount (before|after) the refund in the numeric entry\.')
rule(lambda a,c,m,x,y:refund(a,c,x,y,m),r'Could you update the numeric entry to the charge (before|after) the partial refund\? The original charge is (\d+) and the refund is (\d+)\.')
def signed(add,access,x,y,order):
 add('Single',int(x)-int(y) if order.startswith('first') else int(y)-int(x),f'Compute the signed difference, {order}.',True)
rule(signed,r'Using (\d+) as the first measurement and (\d+) as the second, enter the signed change (first minus second|second minus first) in the numeric entry\.')
rule(lambda a,c,m,x,y:signed(a,c,x,y,m),r'In the numeric entry, record the signed change (first minus second|second minus first), based on a first measurement of (\d+) and a second measurement of (\d+)\.')
def lines(add,access,first,a,b,second,c):
 add('Ordered',[dict(line=first,cost=int(a)+int(b)),dict(line=second,cost=int(c))],
 [('[0].line','Copy the first identifier exactly.',False,first),
 ('[0].cost','Add the two fees on the first line.',True,a+' and '+b),
 ('[1].line','Copy the second identifier exactly.',False,second),
 ('[1].cost','Use the second amount unchanged.',False,c+' unchanged')])
rule(lines,
 r'The first itemized charge should be "([^"]+)" at the sum of (\d+) and (\d+)\. The second should be "([^"]+)" at (\d+) unchanged\.',
 r'For the itemized charges, enter line "([^"]+)" first at the total of fees (\d+) and (\d+), followed by line "([^"]+)" at (\d+) unchanged\.')
meanings={'only the owner':'the owner alone','anyone':'everyone','staff alone':'staff only'}
reps={}
def solve(r):
 tool=r['tool']
 params=tool['parameters']
 keys={v['description'].split()[0]:k for k,v in params.items()}
 assert len(keys)==len(params)==8
 enum=params[keys['Read']]
 access={meanings[meaning]:code for code,meaning in re.findall(r'([\w-]+) means (only the owner|anyone|staff alone) can read it\.',enum['description'])}
 assert set(access.values())==set(enum['enum']) and len(access)==3
 args,ev,ops={},{},{}
 q=prefix.sub('',r['query'],count=1)
 def add(tag,value,description,compute=False):
  key=keys[tag]
  assert key not in args
  args[key]=value
  if tag!='Ordered':description=[('',description,compute,phrase)]
  for sub,op,calc,extract in description:
   path=key+sub
   assert extract in phrase
   ev[path]=[phrase] if extract==phrase else [phrase,extract]
   ops[path]=dict(operation=op,caller_computation_required=calc,api_computation_required=False)
 while q:
  matches=[(i,f,p.match(q)) for i,(f,p) in enumerate(rules) if p.match(q)]
  if len(matches)!=1:
   print('Check:',q)
   return
  index,func,m=matches[0]
  phrase=m.group(0)
  reps.setdefault(index,r['id'])
  func(add,access,*m.groups())
  q=q[len(phrase):].lstrip()
 assert args
 return dict(id=r['id'],arguments=args,field_evidence=ev,operation_hypotheses=ops,ambiguities=[])
if __name__=='__main__':
 result=[solve(r) for r in allrows]
 print('matched',len(result)-result.count(None),'active rules',len(reps),'of',len(rules))

