"""Validate matched initialization/order/frozen controls and read full predictions."""
import argparse
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]


def run(name):
    root=ROOT/'output'/name
    evidence=root/'recovered'/name
    reports={};baselines={};finals={};orders={}
    lines=['# '+name+' 匹配训练读出','','固定共有模型，只训练三个专家；Oracle原语路由、单字段受控语料。',
           'family_id是名字/字段身份组，不代表语义领域OOD；DEV用于探索。','']
    for arm in ('schema','evidence'):
        folder=evidence/arm
        baseline={(r['query_id'],r['mode']):r for r in read(folder/'BASELINE_DEV.jsonl')}
        final={(r['query_id'],r['mode']):r for r in read(folder/'FINAL_DEV.jsonl')}
        updates=read(folder/'UPDATES.jsonl')
        orders[arm]=json.loads((folder/'ORDER.json').read_text())
        baselines[arm]=baseline;finals[arm]=final
        checks={}
        for mode,base_mode in [('shared','planned'),('no_prefix','no_prefix')]:
            changes=[q for q,m in final if m==mode and final[q,m]['stream']['text']!=baseline[q,base_mode]['stream']['text']]
            checks[mode+'_control_changes']=changes
            assert not changes,'Frozen control changed: '+str(changes)
        fixes=[];harms=[]
        for (q,mode),row in final.items():
            if mode!='planned':continue
            old=baseline[q,'planned']['result']['raw_typed_exact'];new=row['result']['raw_typed_exact']
            if new and not old:fixes.append(q)
            if old and not new:harms.append(q)
        summary=json.loads((folder/'READOUT.json').read_text())
        reports[arm]=dict(readout=summary,checks=checks,fixes=fixes,harms=harms,
                          first_update=updates[0],last_update=updates[-1])
        lines+=['## '+arm,'','|模式|n|类型严格|数值语义|','|---|---:|---:|---:|']
        rows={'initial_shared':summary['baseline']['planned'],**{m:summary['final'][m] for m in ('planned','shared','swapped','no_prefix')}}
        for mode,row in rows.items():lines.append(f"|{mode}|{row['n']}|{row['raw_typed_exact']}|{row['raw_semantic']}|")
        lines+=['',f"相对初始共享路径修复{len(fixes)}、损害{len(harms)}。冻结对照输出无变化。",'']
    assert orders['schema']==orders['evidence'],'Mismatched data order'
    assert baselines['schema'].keys()==baselines['evidence'].keys()
    assert all(baselines['schema'][k]['stream']['text']==baselines['evidence'][k]['stream']['text'] for k in baselines['schema']),'Different initialization outputs'
    pair=Counter();ids={}
    for k in finals['schema']:
        if k[1]!='planned':continue
        a=finals['schema'][k]['result']['raw_typed_exact'];b=finals['evidence'][k]['result']['raw_typed_exact']
        label='both_correct' if a and b else 'evidence_only' if b else 'schema_only' if a else 'both_wrong'
        pair[label]+=1;ids.setdefault(label,[]).append(k[0])
    report=dict(arms=reports,paired=dict(pair),paired_ids=ids,matched_initial_text=True,matched_order=True)
    lines+=['两臂初始完整输出与训练顺序一致。最终配对：'+json.dumps(pair,ensure_ascii=False),'']
    (root/'ANALYSIS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(paired=dict(pair),arms={a:{'fixes':len(v['fixes']),'harms':len(v['harms']),
          'seconds':v['readout']['seconds'],'peak_gib':v['readout']['peak_reserved_gib'],
          'first_loss':v['first_update']['loss'],'last_loss':v['last_update']['loss']} for a,v in reports.items()}),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    run(p.parse_args().name)
