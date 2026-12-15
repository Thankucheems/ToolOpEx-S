"""No-oracle constant-adapter transfer on an immutable native DEV coverage panel."""
import argparse
from collections import Counter,defaultdict
import json
import math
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
    assert Path(args.data).name=='DEV.jsonl'
    reference=Path(args.reference);panel=json.loads((reference/'PANEL.json').read_text())
    assert sha(args.data)==panel['data_sha256']
    records={r['query_id']:r for r in map(json.loads,Path(args.data).read_text().splitlines())}
    chosen=[records[q] for q in panel['query_ids']];assert len(chosen)==64
    old={(r['query_id'],r['mode']):r for r in map(json.loads,(reference/'RESULTS.jsonl').read_text().splitlines())}
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['expert_form']=='constant' and delta['grouping']=='shared'
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    object.__setattr__(model,'_expert_input','evidence')
    object.__setattr__(model,'_normalize_expert_input',True)
    model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),
          data_sha256=sha(args.data),panel_sha256=sha(reference/'PANEL.json'),reference_sha256=sha(reference/'RESULTS.jsonl'),
          copy_mix=float(model.pyramid.copy_mix),device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0))
    write(out/'PANEL.json',panel)
    totals=defaultdict(Counter);replays=0
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for row in chosen:
            item=items.tokenize_item(items.build_item(row,tok),tok)
            n=len(item['schema_fields']);assert n>0
            item['expert_assignments']=[0]*n
            full_lm_text=None
            definitions=[('no_prefix_lm',False,'none',1.0),('shared_lm',False,'shared',1.0),
                         ('adapted_lm',False,'planned',1.0),('adapted_l2_lm',False,'planned',1/math.sqrt(n)),
                         ('adapted_l1_lm',False,'planned',1/n),('no_prefix_copy',True,'none',1.0),
                         ('shared_copy',True,'shared',1.0),('adapted_copy',True,'planned',1.0)]
            for mode,copy,route,scale in definitions:
                object.__setattr__(model,'_copy_enabled',copy)
                iv=engine.Intervention('shared',prefix='none') if route=='none' else engine.Intervention(route,scale=scale)
                tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=512);seconds=time.monotonic()-tick
                if mode=='adapted_lm':full_lm_text=stream['text']
                if n==1 and mode in ('adapted_l2_lm','adapted_l1_lm'):assert stream['text']==full_lm_text
                if mode in ('no_prefix_copy','shared_copy'):
                    oldmode='A' if mode=='no_prefix_copy' else 'shared_fields'
                    assert stream['text']==old[row['query_id'],oldmode]['stream']['text'],('Native frozen replay mismatch',row['query_id'],mode)
                    replays+=1
                score=scoring.evaluate(stream['text'],row['arguments'],row['tool']['parameters'])
                f.write(json.dumps(dict(query_id=row['query_id'],family_id=row['family_id'],mode=mode,scale=scale,
                      schema_fields=n,gold_fields=len(row['arguments']),stream=stream,result=score,seconds=seconds),ensure_ascii=False)+'\n');f.flush()
                totals[mode].update(n=1,raw=score['raw_typed_exact'],raw_semantic=score['raw_semantic'],p1=score['p1_typed_exact'],
                                    p1_semantic=score['p1_semantic'],valid=score['valid'],correct_fields=len(score['correct_fields']),
                                    missing=len(score['missing']),extra=len(score['extra']))
    write(out/'READOUT.json',dict(counts=dict(totals),native_control_text_replays=replays,seconds=time.monotonic()-started,
          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','reference','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
