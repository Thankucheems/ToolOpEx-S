"""Read grouping/context controls against an immutable prior semantic run."""
import argparse
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]


def rows(path):
    return {(r['query_id'],r['mode']):r for r in map(json.loads,path.read_text(encoding='utf-8').splitlines())}


def main(name,reference_name,reference_arm):
    root=ROOT/'output'/name;reference=ROOT/'output'/reference_name/'recovered'/reference_name/reference_arm
    rb=rows(reference/'BASELINE_DEV.jsonl');rf=rows(reference/'FINAL_DEV.jsonl')
    order=json.loads((reference/'ORDER.json').read_text());report={}
    lines=['# '+name+' 对照读出','',f'参照：{reference_name}/{reference_arm}。固定初始输出/训练顺序/底座；受控Oracle路由任务。','']
    for folder in sorted((root/'recovered'/name).iterdir()):
        if not (folder/'READOUT.json').exists():continue
        b=rows(folder/'BASELINE_DEV.jsonl');f=rows(folder/'FINAL_DEV.jsonl')
        assert b.keys()==rb.keys() and all(b[k]['stream']['text']==rb[k]['stream']['text'] for k in b)
        assert json.loads((folder/'ORDER.json').read_text())==order
        for k,row in f.items():
            if k[1] in ('shared','no_prefix'):
                base_mode='planned' if k[1]=='shared' else 'no_prefix'
                assert row['stream']['text']==b[k[0],base_mode]['stream']['text'],'Frozen control drift'
        counts=Counter();ids={}
        for k in rf:
            if k[1]!='planned':continue
            a=rf[k]['result']['raw_typed_exact'];c=f[k]['result']['raw_typed_exact']
            label='both_correct' if a and c else 'new_only' if c else 'reference_only' if a else 'both_wrong'
            counts[label]+=1;ids.setdefault(label,[]).append(k[0])
        summary=json.loads((folder/'READOUT.json').read_text())
        loaded=json.loads((folder/'LOADED.json').read_text())
        report[folder.name]=dict(counts=dict(counts),ids=ids,readout=summary,trainable_parameters=loaded['trainable_parameters'],
                                matched_initial=True,matched_order=True,frozen_controls_unchanged=True)
        lines+=['## '+folder.name,'',f"可训练参数：{loaded['trainable_parameters']}。",'','|模式|正确/总数|','|---|---:|']
        for mode in ('planned','shared','swapped','no_prefix'):
            s=summary['final'][mode];lines.append(f"|{mode}|{s['raw_typed_exact']}/{s['n']}|")
        lines+=['','相对参照配对：'+json.dumps(counts,ensure_ascii=False),'']
    (root/'ANALYSIS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    (root/'READOUT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({a:{'counts':v['counts'],'final':v['readout']['final']['planned'],'parameters':v['trainable_parameters']} for a,v in report.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    p.add_argument('--reference',default='R4_INPUT_MATCHED_20261208');p.add_argument('--reference-arm',default='evidence')
    a=p.parse_args();main(a.name,a.reference,a.reference_arm)
