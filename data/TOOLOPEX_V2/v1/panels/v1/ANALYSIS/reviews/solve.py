import json,re,collections
from pathlib import Path
from datetime import datetime
from decimal import Decimal

out=Path(__file__).resolve().parent
files=sorted((out.parent/'blind').glob('r*.jsonl'))
inputs={p:[json.loads(l) for l in p.read_text(encoding='utf8').splitlines()] for p in files}
rows=[r for rs in inputs.values() for r in rs]
q=[r['query'] for r in rows]
sentence={}
for i,s in enumerate(q):
 for a in re.split(r'(?<=[?.]) ',s):
  b=re.sub(r'\b[A-Z][a-z]-\d+/\w\b','ID',a)
  b=re.sub(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b','NAME',b)
  b=re.sub(r'\b[A-Z][a-z]+ \d\d, \d{4}\b','DATE',b)
  b=re.sub(r'\d+','N',b)
  b=re.sub(r'cake order|recording session|catering order|market stand reservation','ITEM',b)
  b=re.sub(r'grower|engineer|baker|chef','ROLE1',b)
  b=re.sub(r'manager|performer|buyer|organizer','ROLE2',b)
  sentence.setdefault(b,[]).append(i)
prefixes={'ref':'Reference for','num':'Single numeric','person':'Name of the designated','date':'Date shown','notify':'Whether to email','list':'Ordered itemized','caption':'Printed caption','scope':'Read access'}
def solve(row):
    params=row['tool']['parameters']
    mapping={}
    for k,v in params.items():
        label,=[a for a,b in prefixes.items() if v['description'].startswith(b)]
        assert label not in mapping
        mapping[label]=k
    assert len(mapping)==len(prefixes)
    roles=re.search(r'include (\w+) and (\w+)\.',params[mapping['person']]['description']).groups()
    description=params[mapping['scope']]['description']
    args,ev,hyp={},{},{}
    def leaf(key,evidence,op,calc=False):
        assert key not in ev and evidence in row['query']
        ev[key]=evidence
        hyp[key]=dict(operation=op,requires_pre_call_computation=calc,computed_by_api=False)
    def put(logical,value,op,calc=False):
        k=mapping[logical]
        assert k not in args
        args[k]=value
        leaf(k,clause,op,calc)
    def person(role,names,case='',dst='person'):
        assert role in names and set(names)==set(roles)
        op='Select the name assigned to the '+role
        x=names[role]
        if case:
            x=x.upper() if case=='uppercase' else x.lower()
            op+=' and convert it to '+case
        put(dst,x,op,bool(case))
    def quoted(s):
        return re.findall('"([^"]+)"',s)
    def nums(s):
        return list(map(int,re.findall(r'\d+',s)))
    def money(n,op):
        assert Decimal(n)==Decimal(f'{n:.2f}')
        put('caption',f'{n:.2f}',op+' and format as text with two decimal places',True)
    sentences=re.split(r'(?<=[?.]) ',row['query'])
    while sentences:
        x=sentences.pop(0)
        if x.startswith(('My correspondence was filed under ',"I'm following up on my call to extension ","I've got file ","I just found our ")):
            continue
        clause=x
        def more(start):
            nonlocal clause
            y=sentences.pop(0)
            assert y.startswith(start), (clause,y,start)
            clause+=' '+y
            return y
        if 'staff only' in x or x.startswith(('Can you restrict who','I want to keep this','Please set read access','Could you let anyone read')):
            if 'staff only' in x:
                meaning='staff alone'
            elif x.startswith(('Can you restrict who','I want to keep this')):
                more(('Nobody except its owner','Limit reading to the owner'))
                meaning='only the owner'
            else:
                meaning='anyone'
            code,=[v for v in params[mapping['scope']]['enum'] if v+' means '+meaning+' can read it.' in description]
            put('scope',code,'Map '+meaning+' to the read-access code defined by the tool')
        elif 'notification' in x:
            if 'by email' in x:
                more('Set that option')
                enable='to get' in x
                assert enable or 'to skip' in x
            else:
                enable=x.endswith('to on?')
                assert enable or x.endswith('to off?')
            put('notify',enable,'Set the notification boolean to '+str(enable).lower())
        elif x.startswith(('We can change','My copy says')):
            raw,=quoted(x)
            option=x if x.startswith('We') else more('The export option')
            which=more('For the date')
            if 'wording' in which:
                put('date',raw,'Copy the original date spelling without applying the optional conversion')
            else:
                assert 'new notation' in which or 'export version' in which
                form=re.search(r'YYYY-MM-DD|YYYYMMDD|MM/DD/YYYY|DD/MM/YYYY',option)[0]
                d=datetime.strptime(raw,'%B %d, %Y')
                val=form.replace('YYYY',f'{d.year:04}').replace('MM',f'{d.month:02}').replace('DD',f'{d.day:02}')
                put('date',val,'Reformat the supplied calendar date as '+form,True)
        elif x.startswith(('The reference is','Could you save the')):
            more(("I'd like the","There's a "))
            s,=quoted(x)
            if 'verbatim' in clause:
                put('ref',s,'Copy the reference exactly despite the optional conversion')
            else:
                assert 'converted form' in clause
                case=re.search(r'uppercase|lowercase',clause)[0]
                put('ref',s.upper() if case=='uppercase' else s.lower(),'Convert the full reference to '+case,True)
        elif x.startswith(('For the reference, could you join','I want a single reference')):
            if x.startswith('I want'):
                more('Connect them')
            a,b,sep=quoted(clause)
            put('ref',a+sep+b,'Join both references in order with one '+repr(sep)+' and no spaces',True)
        elif x.startswith(('My reference has changed','The current reference')):
            more(('Can you copy','Could you copy'))
            a,b=quoted(x)
            put('ref',b if x.startswith('My') else a,'Select the current reference and copy it exactly')
        elif x.startswith(('For the reference, copy','Please copy')):
            ref,=quoted(x)
            put('ref',ref,'Copy the quoted reference exactly')
        elif x.startswith(('My suggested contact','I suggest ')):
            if 'leave the existing contact unchanged' in x:
                assert mapping['person'] not in args
                continue
            assert 'enter that contact name' in x
            name,=re.findall(r'[A-Z][a-z]+ [A-Z][a-z]+',x)
            put('person',name,'Copy the suggested contact name')
        elif x.startswith(('Could you put the complete caption','Please preserve every part')):
            content,=quoted(x)
            put('caption',content,'Copy the entire quoted caption including punctuation and spacing')
        elif x.startswith(("I'd like the name of our ",)) or "'s name as the contact" in x:
            y=more("That's ")
            names={r:n for n,r in re.findall(r'([A-Z][a-z]+ [A-Z][a-z]+) for the (\w+)',y)}
            role,=set(roles)&set(re.findall(r'\w+',x))
            case=re.findall('uppercase|lowercase',x)
            person(role,names,case[0] if case else '')
        elif ' here is ' in x or x.startswith('My ') and ', while ' in x:
            y=more(('For the contact','Can you list'))
            r,a,b,t=re.fullmatch(r'(?:The|My) (\w+)(?: here)? is (.+), (?:while|and) (.+) is (?:my|the) (\w+)\.',x).groups()
            role,=set(roles)&set(y.strip('.?').split())
            case=re.findall('uppercase|lowercase',y)
            person(role,{r:a,t:b},case[0] if case else '')
        elif ' as the ' in x and x.startswith("I've got ") or x.startswith('The ') and ' is ' in x and ' and the ' in x:
            if x.startswith("I've got "):
                names={r:n for n,r in re.findall(r'([A-Z][a-z]+ [A-Z][a-z]+) as the (\w+)',x)}
            else:
                names=dict(re.findall(r'[Tt]he (\w+) is ([A-Z][a-z]+ [A-Z][a-z]+)',x))
            y=more(('Set the','Please put the'))
            r,t=re.findall(r'the (\w+) name',y)
            person(r,names)
            person(t,names,dst='caption')
        elif x.startswith(("I've got fees","Please set two itemized")):
            if x.startswith("I've got"):
                more('Could you update the itemized')
            first,second=quoted(x)
            a,b,c=nums(re.sub('"[^"]+"','',x))
            key=mapping['list']
            assert key not in args
            args[key]=[{'line':first,'cost':a+b},{'line':second,'cost':c}]
            leaf(key+'[0].line',clause,'Copy the first line identifier in the requested order')
            leaf(key+'[0].cost',clause,'Add the two fees on the first line',True)
            leaf(key+'[1].line',clause,'Copy the second line identifier in the requested order')
            leaf(key+'[1].cost',clause,'Copy the unchanged amount for the second line')
        elif x.startswith(('Could you put one person','The fee is ')) and ('split equally' in x or 'bill' in x):
            more(('Please show one person','Split the '))
            fee,count,extra=map(Decimal,nums(clause))
            if 'once before division' in clause:
                money((fee+extra)/count,'Add the one-time charge to the fee, divide by the headcount')
            else:
                assert 'to each share after division' in clause
                money(fee/count+extra,'Divide the fee by the headcount, then add the per-person charge')
        elif x.startswith(("I've got charges","Please put the total of charges")):
            if x.startswith("I've got"):
                more('Could you show their total')
            a,b=nums(x)
            money(a+b,'Add both charges')
        elif x.startswith(("I've got a fee","Can the caption show")):
            more(('For my printed caption','Use two decimal'))
            fee,=nums(x)
            money(fee,'Take the stated fee')
        elif x.startswith(("I've got two independent charges","Could you enter the total of the two separate")):
            if x.startswith("I've got"):
                more('Please put their total')
            a,b=nums(x)
            put('num',a+b,'Add the two independent charges',True)
        elif ' units at ' in x:
            if x.startswith('I need'):
                more('Could you enter their total')
            count,price=nums(x)
            put('num',count*price,'Multiply the unit count by the price per unit',True)
        elif x.startswith(('The estimate is','Could you enter the final charge')):
            more(('Put what','The fee is'))
            fee,floor=nums(clause)
            put('num',max(fee,floor),'Take the larger of the quoted fee and the minimum bill',True)
        elif 'refund' in x or x.startswith('I got '):
            y=more(('The original charge',"I'd like the numeric"))
            if 'refund' in x:
                original,refund=nums(y)
            else:
                refund,original=nums(x)
            if 'before' in x or 'at the outset' in y:
                put('num',original,'Select the original pre-refund charge')
            else:
                assert 'after' in x or 'ended up paying' in y
                put('num',original-refund,'Subtract the refund from the original charge',True)
        elif x.startswith(('I took two readings','Could you put the signed')):
            more(('Could the numeric entry','I measured'))
            first,second=nums(clause)
            if 'first from the second' in clause or 'second minus first' in clause:
                put('num',second-first,'Subtract the first reading from the second and preserve the sign',True)
            else:
                assert 'second from the first' in clause or 'first minus second' in clause
                put('num',first-second,'Subtract the second reading from the first and preserve the sign',True)
        elif '%' in x:
            if x.startswith("I've got"):
                more('Can you fill the numeric')
            rate=int(re.search(r'(\d+)%',x)[1])
            if 'decimal equivalent' in clause or 'zero to one' in clause:
                put('num',rate/100,'Divide the percent value by 100 for the zero-to-one scale',True)
            else:
                assert 'zero to 100' in clause or 'out of a hundred' in clause
                put('num',rate,'Use the stated percentage points on the zero-to-100 scale')
        elif 'centimetres' in x or 'in meters' in x:
            more(("I'd like the numeric entry in metres","It's "))
            cm,=nums(clause)
            put('num',cm/100,'Divide the length in centimetres by 100 to obtain metres',True)
        elif 'another job' in x or x.startswith("I'm tracking two jobs"):
            if x.startswith("I'm tracking"):
                more('I counted')
            more(('Use this','Could you enter this job'))
            _,count=nums(clause)
            put('num',count,"Select this job's count")
        else: raise ValueError(x)
    return dict(id=row['id'],arguments=args,field_evidence=ev,operation_hypotheses=hyp,ambiguities=[])

def validate(t,record):
    assert record.keys()=={'id','arguments','field_evidence','operation_hypotheses','ambiguities'}
    assert record['id']==t['id']
    args=record['arguments']
    params=t['tool']['parameters']
    assert args and set(t['tool']['required'])<=args.keys()<=params.keys()
    def descend(v,spec,k):
        assert type(v) in {'boolean':[bool],'array':[list],'string':[str],'number':[int,float],'object':[dict]}[spec['type']]
        if 'enum' in spec: assert v in spec['enum']
        if type(v)==list:
            assert len(v)==2
            for i,item in enumerate(v):yield from descend(item,spec['items'],k+f'[{i}]')
        elif type(v)==dict:
            assert set(v)==set(spec['required'])==set(spec['properties'])
            for field,value in v.items(): yield from descend(value,spec['properties'][field],k+'.'+field)
        else:
            assert record['field_evidence'][k] in t['query']
            assert record['operation_hypotheses'][k]['computed_by_api'] is False
            yield k
    leaves={key for k,v in args.items() for key in descend(v,params[k],k)}
    assert leaves==record['field_evidence'].keys()==record['operation_hypotheses'].keys()
    if 'leave the existing contact unchanged' in t['query']:
        assert len(args)==1 and params[next(iter(args))]['description'].startswith('Reference')
    return len(leaves)

answers={}
for i,row in enumerate(rows):
    try:
        result=solve(row)
        validate(row,result)
        assert row['id'] not in answers
        answers[row['id']]=result
    except Exception:
        print(i,q[i])
        raise
checked=[]
leaf_count=0
for p,rs in inputs.items():
    path=out/p.name
    path.write_text(''.join(json.dumps(answers[r['id']],ensure_ascii=False)+'\n' for r in rs), encoding='utf8')
    recovered=[json.loads(l) for l in path.read_text(encoding='utf8').splitlines()]
    assert len(recovered)==len(rs)
    for r,a in zip(rs,recovered):
        leaf_count+=validate(r,a)
        assert a==answers[r['id']]
        checked.append(a['id'])
assert len(set(checked))==len(rows)==len(checked)==760
inspected=sorted({i for i in range(len(q)) if i%50<5 or 'scale of zero to 1' in q[i]}|{indices[0] for indices in sentence.values()})
log=dict(
    method='Read the first five queries per file and representative English requests covering every normalized sentence pattern. Examined the visible schema variants. Derived a local clause parser from these requests and applied it independently to each record. Every clause must match. Resolve names and enums from each supplied tool, preserve quoted strings, and compute requested numeric and text values before the edit. Reopened each output to check ID, types, enum membership, nested objects, source excerpts, and leaf coverage.',
    limitations='The inspection sample was purposive. Remaining rows were evaluated by the same rules, so a mistaken interpretation of a recurring construction could affect more than one answer. No external answer key, source data, or live API was used.',
    operation_convention='A pre-call computation is arithmetic, numeric comparison, conversion, formatting, or string transformation. Literal copying, role selection and boolean or enum encoding are direct assignments. The API stores the supplied values and does not compute these fields.',
    inspected_sample_ids=[rows[i]['id'] for i in inspected],
    files=len(files),records=len(checked),leaves=leaf_count,normalized_sentence_patterns=len(sentence),ambiguities=sum(bool(a['ambiguities']) for a in answers.values()))
(out/'REVIEW_LOG.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf8')
print(len(inspected),len(files),len(checked),leaf_count,log['ambiguities'])

