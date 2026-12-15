from review import *
initial={r['id'] for rs in rows for r in rs[:5]}
variations={}
checks=[]
def sample(r):
 q=r['query']
 tool=r['tool']
 item=tool['description'].split('current ')[1].split('.')[0]
 correction=prefix.match(q)
 if correction and 'correction' in correction[0]:assert item in correction[0]
 q=prefix.sub('',q,count=1)
 while q:
  i,m=next((i,p.match(q)) for i,(f,p) in enumerate(rules) if p.match(q))
  scope=m[0]
  mode=tuple(s for s in m.groups() if s in {'converted','verbatim','original','both codes','the first code alone','meters','centimeters','on','off','uppercase','lowercase','before','after','first minus second','second minus first','fraction of one','number of points out of 100','enter that contact name','leave the existing contact unchanged','supplied alternative access code','read access code generated for that intent'})
  variations.setdefault((i,mode),r['id'])
  if 'email notification' in scope or ('read access' in scope and 'caption' not in scope) or 'restrict who can read' in scope:
   assert item in scope
  if 'contact' in scope and 'email notification' not in scope and 'suggest' not in scope:
   people=re.findall(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',scope)
   if len(set(people))!=2:checks.append(r['id'])
   assert all(role in scope for role in next(v['description'] for v in tool['parameters'].values() if v['description'].startswith('Name')).split('include ')[1].strip('.').split(' and '))
  if 'remaining length' in scope:
   x,y,u=m.groups()
   if int(x)*100<=int(y)*(100 if u=='meters' else 1):checks.append(r['id'])
  if 'access code' in scope:
   k,alt,mode,ref=m.groups()
   access=next(v for v in tool['parameters'].values() if 'enum' in v)
   if alt+' means '+next(a for a,b in meanings.items() if b==k) in access['description']:checks.append(r['id'])
  q=q[len(scope):].lstrip()
for r in allrows:sample(r)
extra=(set(variations.values())|set(checks))-initial
if __name__=='__main__':
 print('extra',len(extra),'initial',len(initial),'issues to consider',len(checks))
 for j,r in enumerate(allrows):
  if r['id'] in extra or r['id'] in checks: print(j,r['tool']['name'],r['query'])
