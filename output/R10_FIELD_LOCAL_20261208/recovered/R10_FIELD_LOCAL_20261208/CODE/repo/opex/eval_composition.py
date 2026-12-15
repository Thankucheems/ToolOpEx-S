"""Frozen trained-bank evaluation on two-field exploratory compositions."""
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
from .train_controlled import sha,SEMANTIC_GROUPS,SHUFFLED_GROUPS


@torch.inference_mode()
def evaluate_records(model,tok,records,group,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert all(r['split']=='DEV_COMPOSITION' for r in records)
    mapping={op:0 for op in SEMANTIC_GROUPS} if group=='shared' else SHUFFLED_GROUPS if group=='shuffled' else SEMANTIC_GROUPS
    model.eval();totals=defaultdict(Counter);started=time.monotonic()
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for row in records:
            item=items.tokenize_item(items.build_item(row,tok),tok)
            item['expert_assignments']=[mapping[row['operations_by_field'][field]] for field in item['schema_fields']]
            for mode in ('planned','shared','no_prefix'):
                intervention=engine.Intervention('planned') if mode=='planned' else engine.Intervention('shared') if mode=='shared' else engine.Intervention(prefix='none')
                stream=engine.generate(model,tok,item,intervention,max_tokens=256)
                score=scoring.evaluate(stream['text'],row['arguments'],row['tool']['parameters'])
                result=dict(query_id=row['query_id'],mode=mode,source_query_ids=row['source_query_ids'],
                            operations_by_field=row['operations_by_field'],stream=stream,result=score)
                f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
                totals[mode].update(n=1,valid=score['valid'],raw_typed_exact=score['raw_typed_exact'],
                                    raw_semantic=score['raw_semantic'],correct_fields=len(score['correct_fields']),fields=2)
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    records=[json.loads(x) for x in Path(args.data).read_text().splitlines()]
    assert all(r['split']=='DEV_COMPOSITION' for r in records)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    engine.configure_experts(model,delta.get('expert_form','dense'))
    model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    group=delta.get('grouping','semantic')
    mapping={op:0 for op in SEMANTIC_GROUPS} if group=='shared' else SHUFFLED_GROUPS if group=='shuffled' else SEMANTIC_GROUPS
    object.__setattr__(model,'_expert_input',delta['input'])
    assert delta['input'] in ('schema','evidence'),'Contextual multi-field definition not yet specified'
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(experts=args.experts,expert_sha256=sha(args.experts),base=args.checkpoint,base_sha256=sha(args.checkpoint),
          input=delta['input'],grouping=group,trainable_parameters=0,device=os.environ.get('CUDA_VISIBLE_DEVICES'),data_sha256=sha(args.data)))
    evaluate_records(model,tok,records,group,out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for field in ('model','checkpoint','experts','data','out'):p.add_argument('--'+field,required=True)
    run(p.parse_args())
