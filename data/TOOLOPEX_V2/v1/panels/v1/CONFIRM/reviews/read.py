from pathlib import Path
from collections import Counter,defaultdict
import json, re, sys
paths=sorted(Path('blind').glob('r*.jsonl'))
rows=[[json.loads(s) for s in p.read_text('utf8').splitlines()] for p in paths]
allrows=sum(rows,[])
if __name__=='__main__':
 if sys.argv[1]=='intro':
  print(Counter(r['tool']['description'].split('.')[0] for r in allrows))
  print(Counter(tuple(sorted(p['type'] for p in r['tool']['parameters'].values())) for r in allrows))
 else:
  for i in range(int(sys.argv[1]),int(sys.argv[2])):
   print(i)
   for r in rows[i][:5]:print(r['tool']['name'][5:-5],r['query'])
