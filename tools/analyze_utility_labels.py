"""Validate and join frozen utility executions without interpreting DEV outputs."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'repo'))
from opex.utility_labels import strict_correct,pilot_rows
def read(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def jr(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args()
name='R30_UTILITY_PILOT_20261208' if a.pilot else 'R30_UTILITY_LABELS_20261208'
root=ROOT/'output'/name;run=root/'recovered'/name
completion=jr(root/'COMPLETION.json')['completion'];assert completion['exit_code']==0 and all(j['exit_code']==0 for j in completion['jobs'])
source={};manifest=jr(ROOT/'data/DEMAND_SCOPE_V2/MANIFEST.json')
for split in ('TRAIN','CALIB'):
    rows=read(ROOT/'data/DEMAND_SCOPE_V2'/(split+'.jsonl'))
    if a.pilot:rows=pilot_rows(rows)
    source.update({(split,r['query_id']):r for r in rows})
arms=['shared']+['semantic_'+str(s) for s in (20261208,20261209,20261210)]
outputs={};checks={}
for arm in arms:
    folder=run/arm;loaded=jr(folder/'LOADED.json');readout=jr(folder/'READOUT.json')
    assert loaded['pilot']==a.pilot and loaded['trainable_parameters']==0
    assert all(loaded['data_sha256'][s]==manifest['sha256'][s+'.jsonl'] for s in ('TRAIN','CALIB'))
    assert sha(folder/'PREDICTIONS.jsonl')==readout['predictions_sha256']
    rows=read(folder/'PREDICTIONS.jsonl');idx={(r['split'],r['query_id']):r for r in rows};assert len(rows)==len(idx)==len(source) and idx.keys()==source.keys()
    for key,row in idx.items():
        origin=source[key];assert row['field']==origin['target_field']
        assert row['strict_correct']==strict_correct(row['stream']['text'],row['field'],origin['arguments'][row['field']])
        if arm!='shared':assert row['prompt_sha256']==outputs['shared'][key]['prompt_sha256']
    assert jr(folder/'INPUT_CHECK.json')['all_rows_gold_input_invariant']
    if not a.pilot:
        expected=sum(len(pilot_rows(read(ROOT/'data/DEMAND_SCOPE_V2'/(s+'.jsonl')))) for s in ('TRAIN','CALIB'))
        replay=jr(folder/'PILOT_REPLAY.json');assert len(replay)==expected and all(r['exact_text'] for r in replay)
    outputs[arm]=idx;checks[arm]=dict(loaded=loaded,readout=readout)
report={};utility=[]
for arm in arms[1:]:
    counts=defaultdict(Counter)
    for key,row in outputs[arm].items():
        split,q=key;base=outputs['shared'][key];b=base['strict_correct'];v=row['strict_correct'];gain=int(v)-int(b)
        label='fix' if gain==1 else 'harm' if gain==-1 else 'both_correct' if b else 'both_wrong'
        for strata in (split,split+'/'+row['subtype']):counts[strata].update(n=1,shared_correct=b,adapted_correct=v,oracle_correct=b or v,**{label:1})
        utility.append(dict(split=split,query_id=q,field=row['field'],expert=arm,shared_correct=b,adapted_correct=v,gain=gain,subtype=row['subtype']))
    report[arm]=dict(counts)
audit=dict(pilot=a.pilot,arms=checks,utility_counts=report)
(root/'AUDIT.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'UTILITY.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in utility),encoding='utf-8')
print(json.dumps({arm:{s:c[s] for s in ('TRAIN','CALIB')} for arm,c in report.items()}))
