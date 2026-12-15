from read import *
for name in sorted(set(r['tool']['name'] for r in allrows)):
 tools=[r['tool'] for r in allrows if r['tool']['name']==name]
 print(name, len(tools),len(set(json.dumps(t,sort_keys=True) for t in tools)))
 for t in tools[:1]:
  print({k:v['description'][:10] for k,v in t['parameters'].items()})
  print(next(v['description'] for v in t['parameters'].values() if v.get('enum')))
print(set(v['description'].split(' ')[0] for r in allrows for v in r['tool']['parameters'].values()))
print(Counter(json.dumps(v.get('items'),sort_keys=True) for r in allrows for v in r['tool']['parameters'].values() if v['type']=='array'))
