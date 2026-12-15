from pathlib import Path
import json,re,sys,collections
files={p.name:[json.loads(s) for s in p.read_text(encoding="utf8").splitlines()] for p in sorted(Path('blind').glob('r*.jsonl'))}
rows=sum(files.values(),[])
if __name__=='__main__':
 print(len(rows), len({r["id"] for r in rows}))
 tools={}
 for r in rows:
  t=r["tool"]
  tools.setdefault(t['name'],set()).add(json.dumps(t,sort_keys=True))
 print(len(tools),collections.Counter(map(len,tools.values())))
 print(*list(tools)[:50])
 for i,r in enumerate(rows[:100]):
  if i%50<5 or i<40: print(i,r['tool']['name'][5:-5],r['query'])

