"""Frozen unconditional adapter with one pooled prompt versus per-field repetition."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine,scoring
from .io_utils import write
from .train_controlled import sha


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    source=Path(args.data);records=[json.loads(x) for x in source.read_text().splitlines()]
    if args.kind=='native':
        assert source.name=='DEV.jsonl' and args.panel
        panel=json.loads(Path(args.panel).read_text());assert sha(source)==panel['data_sha256']
        byid={r['query_id']:r for r in records};records=[byid[q] for q in panel['query_ids']];assert len(records)==64
    else:
        manifest=json.loads((source.parent/'MANIFEST.json').read_text());assert sha(source)==manifest['sha256'][source.name]
        assert len(records)==144 and all(r['split']==('DEV_COMPOSITION' if args.kind=='composition' else 'DEV_BINDING') for r in records)
    oldrows=[json.loads(x) for x in Path(args.reference).read_text().splitlines()]
    old={(r['query_id'],r.get('mode',r.get('route'))):r for r in oldrows}
    mapping={'no_prefix':'no_prefix','field_shared':'shared','field_adapted':'planned'}
    if args.kind=='native':mapping={'no_prefix':'no_prefix_lm','field_shared':'shared_lm','field_adapted':'adapted_lm'}
    elif args.kind=='binding':mapping.pop('field_adapted')
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['expert_form']=='constant' and delta['grouping']=='shared'
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False);model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),data_sha256=sha(source),
          reference_sha256=sha(args.reference),device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0,kind=args.kind))
    modes={
        'no_prefix':engine.Intervention('shared',prefix='none'),
        'field_shared':engine.Intervention('shared'),
        'field_adapted':engine.Intervention('planned'),
        'global_shared':engine.Intervention('shared',prefix_pool='mean'),
        'global_adapted':engine.Intervention('planned',prefix_pool='mean'),
        'global_constant':engine.Intervention('planned',prefix_pool='mean',state_scale=0),
        'global_zero':engine.Intervention('shared',prefix_pool='mean',prefix='zero')
    }
    totals=defaultdict(Counter);replays=0
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for row in records:
            item=items.tokenize_item(items.build_item(row,tok),tok);n=len(item['schema_fields']);assert n>0
            item['expert_assignments']=[0]*n;previous={}
            for mode,iv in modes.items():
                tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=512 if args.kind=='native' else 256)
                seconds=time.monotonic()-tick
                if mode in mapping:
                    assert stream['text']==old[row['query_id'],mapping[mode]]['stream']['text'],('Frozen replay mismatch',args.kind,row['query_id'],mode)
                    replays+=1
                if n==1 and mode in ('global_shared','global_adapted'):
                    assert stream['text']==previous[mode.replace('global','field')]
                previous[mode]=stream['text']
                result=scoring.evaluate(stream['text'],row['arguments'],row['tool']['parameters'])
                f.write(json.dumps(dict(query_id=row['query_id'],mode=mode,schema_fields=n,stream=stream,result=result,seconds=seconds),ensure_ascii=False)+'\n');f.flush()
                totals[mode].update(n=1,raw=result['raw_typed_exact'],semantic=result['raw_semantic'],p1_semantic=result['p1_semantic'],
                      valid=result['valid'],correct_fields=len(result['correct_fields']),caps=not stream['terminated'])
    write(out/'READOUT.json',dict(counts=dict(totals),reference_text_replays=replays,seconds=time.monotonic()-started,
          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','reference','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--kind',choices=['native','composition','binding'],required=True)
    p.add_argument('--panel')
    run(p.parse_args())
