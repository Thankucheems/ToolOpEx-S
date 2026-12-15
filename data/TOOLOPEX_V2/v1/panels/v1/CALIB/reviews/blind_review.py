import json, collections, pathlib, re
files = sorted(pathlib.Path('blind').glob('r*.jsonl'))
rows = [json.loads(line) for f in files for line in f.read_text(encoding='utf8').splitlines()]

def clauses(r):
 return re.findall(r'(?:Could|Would) you .*?(?= (?:Could|Would) you |$)',r['query'])
def templ(s):
 s=re.sub(r'"([^"]*)"',lambda m:m.group() if len(m[1])<2 else '"V"',s)
 s=re.sub(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b','PERSON',s)
 s=re.sub('pitch reservation|stall booking|gallery installation|laundry order','JOB',s)
 for roles,tok in [('ranger|vendor|attendant|curator','A'),('camper|coordinator|customer|installer','B')]:
  s=re.sub(roles,tok,s)
 return re.sub(r'\d+','#',s)
representatives={}
for i,r in enumerate(rows):
 for s in clauses(r): representatives.setdefault(templ(s),(i,s))

from datetime import datetime
import calendar
root=pathlib.Path('reviews')
prefix={'Name of':'contact','Reference for':'reference','Printed caption':'caption','Whether to':'mail','Date shown':'date','Ordered itemized':'lines','Single numeric':'number','Read access':'access'}
def toolmap(tool):
    keys={next(v for p,v in prefix.items() if a['description'].startswith(p)):k for k,a in tool['parameters'].items()}
    assert len(keys)==len(prefix) and tool['required']==[] and 'Unmentioned fields stay as they are.' in tool['description']
    return keys
def solve(row):
    keys=toolmap(row['tool'])
    params=row['tool']['parameters']
    args={}; evidence={}; ops={}
    parts=clauses(row)
    q=row['query']
    context=q[:q.index(parts[0])]
    job=re.search('current (.+?)\\.',row['tool']['description'])[1]
    assert re.fullmatch(rf"(?:I'm at desk \d+, following up on ticket [A-Z][a-z]-\d+/[A-Za-z]\. |I'm calling about the {job} in support file [A-Z][a-z]-\d+/[A-Za-z]\. |The {job} is on page \d+ of our ledger\. |Here is a change for the {job} from queue \d+\. )?",context),context
    assert context+' '.join(parts)==q
    for s in parts:
        def explain(path, op, excerpt=None):
            assert path not in evidence
            evidence[path]=excerpt or s
            assert evidence[path] in q
            ops[path]={'operation':op,'api_computes':False}
        def add(slot,value,op):
            key=keys[slot]
            assert key not in args
            args[key]=value
            explain(key,op)
        def converted(x):
            if 'uppercase' in s: return x.upper(),'uppercase'
            assert 'lowercase' in s
            return x.lower(),'lowercase'
        quoted=re.findall(r'"([^"]*)"',s)
        nums=list(map(int,re.findall(r'\d+',re.sub('"[^"]*"','',s))))
        if 'notification' in s:
            on,=re.findall(r'\b(on|off) for',s)
            add('mail',on=='on',f'Encode {on} as a boolean.')
        elif 'read' in s:
            role='staff' if 'staff' in s else 'owner' if 'owner' in s else 'anyone'
            phrase={'staff':'staff alone can read it','owner':'only the owner can read it','anyone':'anyone can read it'}[role]
            desc=params[keys['access']]['description']
            code,=re.findall(r'([\w-]+) means '+phrase,desc)
            assert role!='anyone' or 'anyone' in s or 'everyone' in s
            add('access',code,f'Look up the access code for "{phrase}" in this tool.')
        elif 'itemized' in s:
            first,second=quoted; a,b,c=nums
            key=keys['lines']
            assert key not in args and first!=second
            args[key]=[{'line':first,'cost':a+b},{'line':second,'cost':c}]
            for j,name in enumerate(quoted):
                path=f'{key}[{j}]'
                explain(path+'.line',f'Copy the identifier of charge {j+1} in the requested order.',name)
                explain(path+'.cost',f'Add {a} and {b} for the first charge.' if not j else 'Copy the unchanged second cost.',s[s.index(name)-1:s.index(str(b),s.index('fees ')+5+len(str(a)))+len(str(b))] if not j else s[s.index(name)-1:])
        elif 'date ' in s:
            val,=quoted
            date=datetime.strptime(val,'%B %d, %Y')
            form,=[f for f in ['YYYY-MM-DD','YYYYMMDD','DD/MM/YYYY','MM/DD/YYYY'] if f in s]
            if 'original' in s:
                add('date',val,'Copy the original date string without conversion.')
            else:
                assert 'converted' in s
                mask=form.replace('YYYY','%Y').replace('MM','%m').replace('DD','%d')
                add('date',date.strftime(mask),'Reformat the date as '+form+'.')
        elif 'reference' in s:
            if 'between them' in s:
                a,b,sep=quoted
                add('reference',a+sep+b,'Join the two identifiers in order with one "'+sep+'" and no spaces.')
            elif 'converted form' in s or 'converted version' in s:
                v,op=converted(quoted[0])
                add('reference',v,'Convert the entire reference to '+op+'.')
            else:
                assert any(p in s for p in ['verbatim','exactly','suggested contact'])
                add('reference',quoted[0],'Copy the requested reference verbatim.')
                if 'suggested contact' in s and 'unchanged' not in s:
                    name,=re.findall(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',s)
                    add('contact',name,'Copy the explicitly requested suggested contact.')
        elif 'contact' in s:
            request=s.split('?')[0]
            roles=dict(re.findall(r'\b(\w+) is ([A-Z][a-z]+ [A-Z][a-z]+)',s))
            assert len(roles)==2 and all(x in params[keys['contact']]['description'] for x in roles)
            if 'caption' in request:
                for slot in ('caption','contact'):
                    role,=re.findall(r'(\w+) (?:as|is) '+slot,request)
                    add(slot,roles[role],f'Select the {role} and copy the name into the {slot}.')
            else:
                role,=[w for w in roles if w in request]
                name=roles[role]
                if 'case' in request:
                    v,op=converted(name)
                    add('contact',v,f'Select the {role} and convert the full name to {op}.')
                else: add('contact',name,f'Select the {role} and copy the exact name.')
        elif 'caption' in s:
            if quoted:
                text,=quoted
                add('caption',text,'Copy the complete caption including punctuation and spaces.')
            else:
                if 'minimum' in s:
                    base,fee,m=nums
                    if 'before adding' in s:
                        val=max(base,m)+fee
                        op=f'Take the larger of {base} and {m}, then add {fee}.'
                    else:
                        assert 'after adding' in s
                        val=max(base+fee,m)
                        op=f'Add {base} and {fee}, then take the larger of this sum and {m}.'
                elif 'total' in s:
                    a,b=nums
                    val=a+b
                    op=f'Add {a} and {b}.'
                else:
                    val,=nums
                    op='Use the stated fee.'
                add('caption',f'{val:.2f}',op+' Format as a bare string with two decimal places.')
        elif 'numeric entry' in s:
            if 'requested count' in s:
                val=nums[0];op='Select the requested count and ignore the other job.'
            elif 'refund' in s:
                x,y=nums
                if 'before' in s: val=x;op='Select the charge before the refund.'
                else:
                    assert 'after' in s
                    val=x-y;op=f'Subtract refund {y} from charge {x}.'
            elif 'final charge' in s:
                x,y=nums
                val=max(x,y);op=f'Take the larger of fee {x} and minimum {y}.'
            elif 'signed change' in s:
                a,b=nums
                if 'second minus first' in s:a,b=b,a
                else:assert 'first minus second' in s
                val=a-b;op=f'Subtract {b} from {a}, retaining the sign.'
            elif 'total cost' in s:
                x,y=nums
                val=x*y;op=f'Multiply {x} units by {y} per unit.'
            elif 'charges' in s:
                x,y=nums
                val=x+y;op=f'Add the two charges {x} and {y}.'
            elif 'meters' in s:
                x,=nums
                val=x/100;op=f'Divide {x} cm by 100 to get meters.'
            else:
                x=int(re.search(r'(\d+)%',s)[1])
                if 'fraction of one' in s:
                    val=x/100;op=f'Divide {x} by 100 to express the rate as a fraction of one.'
                else:
                    assert 'points out of 100' in s
                    val=x;op='Use the percentage numeral directly as points out of 100.'
            add('number',val,op)
        else:raise ValueError(s)
    return dict(id=row['id'],arguments=args,field_evidence=evidence,operation_hypotheses=ops,ambiguities=[])

results=[]
for i,r in enumerate(rows):
    try:results.append(solve(r))
    except:
        print(i,r['query'])
        raise

from decimal import Decimal
def verify_value(value, schema, path):
    t=schema['type']
    assert type(value) in {'object':(dict,), 'array':(list,), 'string':(str,), 'number':(float,int), 'boolean':(bool,)}[t]
    if 'enum' in schema: assert value in schema['enum']
    if t=='object':
        assert schema['properties'].keys()>=value.keys()>=set(schema['required'])
        return set().union(*(verify_value(v,schema['properties'][k],(path+'.' if path else '')+k) for k,v in value.items()))
    if t=='array':
        assert len(value)==2
        return set().union(*(verify_value(v,schema['items'],f'{path}[{i}]') for i,v in enumerate(value)))
    return {path}
def verify(original,review):
    assert set(review)=={'id','arguments','field_evidence','operation_hypotheses','ambiguities'}
    assert original['id']==review['id']
    t=original['tool']; q=original['query'];args=review['arguments']
    paths=verify_value(args,{'properties':t['parameters'],'type':'object','required':t['required']},'')
    assert paths==set(review['field_evidence'])==set(review['operation_hypotheses'])
    assert all(v and v in q for v in review['field_evidence'].values())
    assert all(v['api_computes']==False and v['operation'] for v in review['operation_hypotheses'].values())
    n=len(re.findall(r'(?:Would|Could) you ',q))+int('assign the names' in q or 'use the two names' in q or ('suggested contact' in q and 'contact unchanged' not in q))
    assert len(args)==n
    for k,v in args.items():
        schema=t['parameters'][k]
        if schema['type']=='array':
            parts=re.search(r'itemized charges .*?"([^"]+)"[^"]+?fees (\d+) and (\d+).*?"([^"]+)"\D+(\d+) unchanged',q)
            one,x,y,two,z=parts.groups()
            assert v==[dict(line=one,cost=int(x)+int(y)),dict(line=two,cost=int(z))]
            continue
        s=review['field_evidence'][k]
        if 'enum' in schema:
            target='staff' if 'staff' in s else 'owner' if 'owner' in s else 'anyone'
            assert target in schema['description'].split(v+' means ')[1].split('.')[0]
        elif type(v)==bool:
            assert v==(' off ' not in s)
        elif schema['type']=='number':
            val=Decimal(str(v));nums=list(map(int,re.findall(r'\d+',s)))
            if '%' in s:
                rate=int(re.search(r'(\d+)%',s)[1])
                assert val*(100 if 'fraction' in s else 1)==rate
            elif 'cm' in s: assert val*100==nums[0]
            else:
                a,b=nums
                if 'units' in s: assert val/a==b
                elif 'minimum' in s: assert val in nums and val>=a and val>=b
                elif 'before' in s or 'count' in s: assert val==a
                elif 'after' in s or 'first minus' in s: assert val+b==a
                elif 'second minus' in s: assert val+a==b
                else: assert val-b==a and 'total' in s
        elif 'date ' in s:
            source=s.split('"')[1]
            if 'original' in s:assert v==source
            else:
                m,d,y=source.replace(',','').split()
                assert v==re.search(r'(YYYY-MM-DD|YYYYMMDD|DD/MM/YYYY|MM/DD/YYYY)',s)[1].replace('YYYY',y).replace('MM',str(list(calendar.month_name).index(m)).zfill(2)).replace('DD',d)
        elif 'reference' in s and schema['description'].startswith('Reference'):
            quoted=s.split('"')[1::2]
            if len(quoted)==3: assert v==quoted[2].join(quoted[:2])
            elif 'verbatim' in s or 'case' not in s: assert v==quoted[0]
            else: assert v.casefold()==quoted[0].casefold() and v.isupper()==('uppercase' in s)
        elif 'suggested contact' in s: assert v in s and 'contact unchanged' not in s
        elif 'contact' in s:
            dest='contact' if schema['description'].startswith('Name') else 'caption'
            role=re.search(r'(\w+) (?:is|as) '+dest,s.split('?')[0]) if 'caption' in s else None
            options=re.findall(r'(\w+) is ([A-Z][a-z]+ [A-Z][a-z]+)',s)
            ans,=[name for r,name in options if (r==role[1] if role else r in s.split('?')[0])]
            assert v==(ans.lower() if 'lowercase' in s else ans.upper() if 'uppercase' in s else ans)
        elif '"' in s: assert v==s.split('"')[1]
        else:
            nums=list(map(int,re.findall(r'\d+',s)))
            assert re.fullmatch(r'\d+\.00',v)
            if len(nums)==3:
                a,b,c=nums
                assert Decimal(v)==a+b+max(0,c-a-(b if 'after' in s else 0))
            else: assert Decimal(v)==sum(nums)
for orig,review in zip(rows,results):
    try: verify(orig,review)
    except: print(orig['query'],review);raise
print(len(results),len(representatives),sum(len(r['field_evidence']) for r in results))

root.mkdir(exist_ok=True)
def serialize(obj):return json.dumps(obj,ensure_ascii=False,allow_nan=False)
def write(name,text):
    data=text.encode('utf-8')
    assert (root/name).write_bytes(data)==len(data)
ids=set(); start=0; inspected={}; first=[]; wider=[]
for f in files:
    src=[json.loads(line) for line in f.read_text(encoding='utf8').splitlines()]
    text=''.join(serialize(x)+'\n' for x in results[start:start+len(src)])
    parsed=[json.loads(line) for line in text.splitlines()]
    assert len(parsed)==len(src)
    for x,y in zip(src,parsed):
        verify(x,y)
        assert y['id'] not in ids
        ids.add(y['id'])
    first.extend(range(start,start+min(5,len(src))))
    start+=len(src)
    write(f.name,text)
assert ids=={r['id'] for r in rows} and len(ids)==start==760
reps=sorted({i for i,s in representatives.values()})
extra=sorted({i for i,r in enumerate(rows) if 'itemized' in r['query'] or 'suggested contact' in r['query']})
inspected=sorted(set(first+reps+extra))
def sample(seq): return [rows[i]['id'] for i in seq]
log={
'method':'Blind English review using each supplied query and its tool definition. Read the opening five requests of every batch, representative clauses across distinct phrasing and operand orders, and every itemized or suggested-contact clause. Used a local rule parser to handle repetition across the full collection. Matched meanings to parameter descriptions and enum definitions on each row. Excluded support metadata and unchanged fields. Treated the API as storing supplied values because no computation by the API was specified.',
'limitations':'The sample IDs include both whole-query and clause-level inspection. Other requests were processed and verified by rules, without individual manual review. No external answer key or live API was consulted. The rules are specific to the visible phrasing and tool descriptions.',
'inspected_sample_ids':sample(inspected),
'first_five_per_file_ids':sample(first),
'construction_example_ids':sample(reps),
'itemization_and_contact_suggestion_ids':sample(extra),
'validation':'Checked exact ID coverage and order per file, schema types and enum values, number of updates, array order, leaf coverage, verbatim source evidence, and value checks including inverse arithmetic, case, date, and formatting checks on serialized JSON.',
'files':len(files),'rows':len(ids),'leaves':sum(len(r['field_evidence']) for r in results),'ambiguities':sum(len(r['ambiguities']) for r in results),'inspected_sample_count':len(inspected),'clause_patterns':len(representatives)}
write('REVIEW_LOG.json',json.dumps(log,ensure_ascii=False,indent=2)+'\n')
print({k:v for k,v in log.items() if type(v)==int})
