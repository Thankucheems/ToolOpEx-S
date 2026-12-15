"""Paired within-checkpoint readout; immutable raw outputs, versioned re-scoring."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repo'))
from opex import scoring


def mean(values):
    return statistics.mean(values) if values else None


def main(name):
    base=ROOT/'output'/name
    recovered=base/'recovered'/name
    gold={r['query_id']:r for r in map(json.loads,(ROOT/'data/CYCLE3_DATA/DEV.jsonl').read_text(encoding='utf-8').splitlines())}
    report={'score_version':scoring.VERSION,'design':'action-coverage DEV diagnostic; not population estimate','runs':{},'single_field':{}}
    markdown=['# '+name+' 配对诊断','', 'DEV操作覆盖面板，不估计总体成绩；表中配对变化相对同checkpoint的shared_fields。', '']
    rescored=[]
    for folder in sorted(recovered.glob('S*')):
        if not (folder/'RESULTS.jsonl').exists(): continue
        rows=[json.loads(x) for x in (folder/'RESULTS.jsonl').read_text(encoding='utf-8').splitlines()]
        indexed={(r['query_id'],r['mode']):r for r in rows}
        modes=list(dict.fromkeys(r['mode'] for r in rows))
        ids=list(dict.fromkeys(r['query_id'] for r in rows))
        assert len(indexed)==len(rows)==len(ids)*len(modes),'Incomplete/duplicate diagnostic matrix'
        for row in rows:
            rec=gold[row['query_id']]
            row['v2']=scoring.evaluate(row['stream']['text'],rec['arguments'],rec['tool']['parameters'])
            rescored.append({'run':folder.name,'query_id':row['query_id'],'mode':row['mode'],'score':row['v2']})
        result={}
        for mode in modes:
            selected=[indexed[q,mode] for q in ids]
            metrics={k:sum(r['v2'][k] for r in selected) for k in ('valid','full_json_object','raw_typed_exact','raw_semantic','p1_typed_exact','p1_semantic','field_set_exact')}
            metrics.update(n=len(selected),legacy_semantic=sum(r['result']['semantic'] for r in selected),
                           mean_nll=mean([r['loss'] for r in selected]))
            family=defaultdict(list)
            fixes,harms,diffs=[],[],[]
            by_action=defaultdict(lambda:defaultdict(list))
            for row in selected:
                q=row['query_id'];control=indexed[q,'shared_fields']
                a,b=control['v2']['p1_semantic'],row['v2']['p1_semantic']
                family[row['family_id']].append(b)
                if b and not a:fixes.append(q)
                if a and not b:harms.append(q)
                if row['stream']['text']!=control['stream']['text']:diffs.append(q)
                for f,v in row['field_nll'].items():
                    action=row.get('labels',{}).get(f,{}).get('action','unknown')
                    d=by_action[action]
                    d['nll_delta'].append(v-control['field_nll'][f])
                    d['value_correct'].append(f in row['v2']['correct_fields'])
                    d['control_value_correct'].append(f in control['v2']['correct_fields'])
            metrics.update(family_macro=mean([mean(v) for v in family.values()]),
                           paired_fixes=fixes,paired_harms=harms,text_changes=diffs,
                           by_legacy_action={a:{'n':len(d['nll_delta']),'mean_nll_delta':mean(d['nll_delta']),
                                                'value_correct':sum(d['value_correct']),
                                                'control_value_correct':sum(d['control_value_correct'])} for a,d in by_action.items()})
            result[mode]=metrics
        report['runs'][folder.name]=result
        if (folder/'FIELD_MATRIX.jsonl').exists():
            grouped=defaultdict(list)
            for sample in map(json.loads,(folder/'FIELD_MATRIX.jsonl').read_text(encoding='utf-8').splitlines()):
                for row in sample['rows']:
                    grouped[row['action'],row['expert']].append(row['nll']-row['base_nll'])
            report['single_field'][folder.name]={str(k):dict(n=len(v),mean_delta=mean(v),median_delta=statistics.median(v),
                improved_over_0_001=sum(x < -0.001 for x in v),harmed_over_0_001=sum(x > 0.001 for x in v)) for k,v in grouped.items()}
        markdown += ['## '+folder.name,'','|模式|n|旧semantic|v2 raw严格|v2 P1语义|修复/损害|输出变化|平均NLL|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for mode,m in result.items():
            markdown.append(f"|{mode}|{m['n']}|{m['legacy_semantic']}|{m['raw_typed_exact']}|{m['p1_semantic']}|{len(m['paired_fixes'])}/{len(m['paired_harms'])}|{len(m['text_changes'])}|{m['mean_nll']:.4f}|")
        markdown += ['','逐字段差异及query_id见ANALYSIS_V2.json；value NLL沿用历史token scope，可能包含逗号/边界token，不等同纯值语义。','']
    (base/'ANALYSIS_V2.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (base/'RESCORED_V2.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rescored)+'\n',encoding='utf-8')
    (base/'READOUT_ZH.md').write_text('\n'.join(markdown),encoding='utf-8')
    print('\n'.join(markdown))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    main(p.parse_args().name)
