"""Field-level paired damage including calls already wrong under the baseline."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.field_local_probe import assemble
from opex.scoring import equal

p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();root=ROOT/'output'/args.run
def read(path):return map(json.loads,path.read_text(encoding='utf-8').splitlines())
source={r['query_id']:r for r in read(ROOT/'data/NATIVE_DEV_PANEL64/SOURCE.jsonl')}
path=ROOT/'output/R24_NATIVE_MATCHED_20261208/recovered/R24_NATIVE_MATCHED_20261208/legacy_replay/FIELDS.jsonl'
baseline={(r['query_id'],r['field']):r['stream']['text'] for r in read(path) if r['mode']=='shared'}
report=defaultdict(lambda:dict(counts=Counter(),fixes=[],harms=[]))
with (root/'REPLAY_PREDICTIONS.jsonl').open(encoding='utf-8') as f:
    for row in map(json.loads,f):
        if row['split']!='NATIVE':continue
        key='/'.join((row['head'],row['model'],row['plan']));s=report[key];gold=source[row['query_id']]['arguments']
        for field,text in row['field_outputs'].items():
            if field not in gold:continue
            before=baseline[row['query_id'],field];a,_=assemble({field:text});b,_=assemble({field:before})
            aok=a is not None and equal(a[field],gold[field]);bok=b is not None and equal(b[field],gold[field])
            s['counts'].update(n=1,correct=aok,baseline_correct=bok,fixes=aok and not bok,harms=bok and not aok)
            if aok!=bok:s['fixes' if aok else 'harms'].append(dict(query_id=row['query_id'],field=field,before=before,after=text))
result={k:dict(v,counts=dict(v['counts'])) for k,v in report.items()}
(root/'NATIVE_FIELD_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
for key,v in result.items():
    if key.startswith('contextual_20261208/pair_semantic'):
        print(json.dumps(dict(key=key,counts=v['counts'],harms=[(r['query_id'],r['field']) for r in v['harms']]),ensure_ascii=False))
