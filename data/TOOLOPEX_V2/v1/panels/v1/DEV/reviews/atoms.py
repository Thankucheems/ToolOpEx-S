from patterns import *
jobs=jobs.replace('grocery order','grocery delivery')
roles=r'\b(?:machinist|foreman|inspector|motorist|volunteer|supervisor|shopper|courier|sender|director|stagehand)\b'
lens=r'\b(?:parcel strap|curtain cord|signage cord|metal strip|packing ribbon)\b'
name=r'\b[A-Z][a-z]+ [A-Z][a-z]+\b'
def norm(s):
 for regex,repl in [(r'"[^"]+"','@'),(jobs,'job'),(lens,'length'),(roles,'role'),(name,'NAME'),(r'\d+','#')]:
  s=re.sub(regex,repl,s)
 return s
def sentences(q): return re.split(r'(?<=\.) ',strip(q))
pat={}
for i,r in enumerate(rows):
 for s in sentences(r['query']):pat.setdefault(norm(s),[]).append(i)
if __name__=='__main__':
 for j,(p,idx) in enumerate(pat.items()):print(j,len(idx),idx[0],ascii(p))

