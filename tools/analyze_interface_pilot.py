import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];NAME='R19_INTERFACE_PILOT_20261208';root=ROOT/'output'/NAME
plan=json.loads((root/'PLAN.json').read_text());report=[]
reference=json.loads((ROOT/'output/R8_CONSTANT_20261208/recovered/R8_CONSTANT_20261208/semantic/ORDER.json').read_text())['query_ids'][:2]
for job in plan['jobs']:
    folder=root/'recovered'/NAME/job['name'];loaded=json.loads((folder/'LOADED.json').read_text());args=loaded['args']
    readout=json.loads((folder/'READOUT.json').read_text());assert readout['steps']==2 and readout['dev_evaluated'] is False
    assert json.loads((folder/'ORDER.json').read_text())['query_ids']==reference
    assert loaded['trainable_parameters']=={'semantic':9216,'shared':3072,'type':6144}[args['grouping']]
    checks=json.loads((folder/'INTERFACE_CHECK.json').read_text())
    assert {c['target_index'] for c in checks}==({0} if args['interface']=='target_single' else {0,1})
    for c in checks:
        assert c['prefix_fields']==[c['target_index']] and c['cached_relative_rms']<0.03
        assert c['gradient_norms'][c['bank']]>0 and sum(v>0 for v in c['gradient_norms'])==1
    gains=json.loads((folder/'CONSTANT_GAINS.json').read_text());assert sum(gains['counts'])==1728
    if args['interface']=='target_single' and args['grouping']!='type':
        old=ROOT/'output/R8_CONSTANT_20261208/recovered/R8_CONSTANT_20261208'/args['grouping']/'CONSTANT_GAINS.json'
        assert gains==json.loads(old.read_text())
    report.append(dict(job=job['name'],checks=checks,gains=gains,seconds=readout['seconds'],peak_reserved_gib=readout['peak_reserved_gib']))
(root/'AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(dict(jobs=len(report),rms_range=[min(c['cached_relative_rms'] for r in report for c in r['checks']),max(c['cached_relative_rms'] for r in report for c in r['checks'])],
                     min_argmax_agreement=min(c['cached_argmax_agreement'] for r in report for c in r['checks']),
                     max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in report))))
