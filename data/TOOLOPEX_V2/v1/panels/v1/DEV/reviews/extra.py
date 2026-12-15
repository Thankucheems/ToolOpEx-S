from atoms import *
samples={i for i in range(len(rows)) if i%50<5 or i<40}
seen=set()
for i in samples:seen.update(map(norm,sentences(rows[i]['query'])))
examples=set()
for p,idx in pat.items():
 if p not in seen: examples.add(idx[0])
if __name__=='__main__':
 for i in sorted(examples): print(i,ascii(rows[i]['query']))
 for i,r in enumerate(rows):
  s=strip(r['query'])
  if 'points' in s and 'out of 100.' not in s:print('rate',i,s)
  if 'partial refund' in s and (lambda x:int(x[0])<=int(x[1]))(re.findall(r'\d+',s)[:2]):print('refund',i,s)
  if 'job' in s and (lambda x:x[0]==x[1])(re.findall(r'(?<!-)\b\d+\b(?!, \d{4})',s)[:2]):print('count',i,s)
 print(len(samples|examples))

