from collections import Counter,defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];root=ROOT/'output/R31_UTILITY_ROUTER_20261208'
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
labels=read(ROOT/'output/R30_UTILITY_LABELS_20261208/UTILITY.jsonl');fit=jr(root/'FIT_READOUT.json')
reports={}
for h in fit['heads']:
    policy={(r['split'],r['query_id'],r['field']):r['enabled'] for r in read(root/'heads'/h['name']/'PREDICTIONS.jsonl')}
    demand={(r['split'],r['query_id'],r['field']):r['bank']>=0 for r in read(ROOT/'output/R26_SCHEMA_DEMAND_20261208/recovered/R26_SCHEMA_DEMAND_20261208/routing'/('contextual_'+str(h['seed'])+'_PREDICTIONS.jsonl'))}
    counts=defaultdict(Counter)
    for r in labels:
        if r['expert']!=h['expert']:continue
        key=r['split'],r['query_id'],r['field'];en=policy[key];dn=demand[key]
        b=r['shared_correct'];a=r['adapted_correct'];u=a if en else b;d=a if dn else b
        for group in (r['split'],r['split']+'/'+r['subtype']):
            counts[group].update(n=1,shared=b,adapted=a,utility=u,demand=d,utility_enabled=en,demand_enabled=dn,
                available_fixes=a and not b,retained_fixes=en and a and not b,
                available_harms=b and not a,retained_harms=en and b and not a)
    reports[h['name']]=dict(counts)
checks=read(ROOT/'output/R31_UTILITY_LIVE_20261208/recovered/R31_UTILITY_LIVE_20261208/live/CHECKS.jsonl')
live=jr(ROOT/'output/R31_UTILITY_LIVE_20261208/recovered/R31_UTILITY_LIVE_20261208/live/READOUT.json')
assert len(checks)==168==live['n'] and all(c['exact_text'] for c in checks) and live['all_text_exact']
(root/'SUBTYPE_AUDIT.json').write_text(json.dumps(dict(heads=reports,live=live),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({h:{k:v for k,v in r.items() if k=='CALIB' or (h==fit['heads'][0]['name'] and k.startswith('CALIB/'))} for h,r in reports.items()}))
