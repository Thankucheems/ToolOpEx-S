from inspect_data import *
jobs=r'(?:parking permit|production run|volunteer shift|parcel collection|stage setup|grocery order)'
codes=r'[A-Z][a-z]-\d+/[a-zA-Z]'
def strip(s):
 return re.sub(r'^(?:Working from the [^.]+ worksheet on page \d+|Shift notes for support case '+codes+r' follow|Worklist item \d+ concerns this [^.]+|Desk \d+ handoff, case '+codes+r')\. ','',s)
tn={r['tool']['name']:r['tool'] for r in rows}
if __name__=='__main__':
 for k,t in tn.items():
  print(k)
  for f,v in t['parameters'].items(): print(' ',f,v['type'],v['description'])
 pat={}
 for i,r in enumerate(rows):
  s=strip(r['query'])
  p=re.sub(r'"[^"]*"','@',s)
  p=re.sub(jobs,'~',p)
  p=re.sub(r'\d+','#',p)
  p=re.sub(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b','NAME',p)
  pat.setdefault(p,[]).append(i)
 print('patterns',len(pat))
 for p,ids in list(pat.items())[:100]:print(ids[0],len(ids),p)

