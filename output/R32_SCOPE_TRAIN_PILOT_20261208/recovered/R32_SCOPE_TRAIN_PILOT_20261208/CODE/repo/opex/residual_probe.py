"""TRAIN-only residual means; frozen full/mean/centered inference interventions."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine,scoring
from .io_utils import write
from .train_controlled import build,sha,SEMANTIC_GROUPS,SHUFFLED_GROUPS


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();data=Path(args.data)
    manifest=json.loads((data/'MANIFEST.json').read_text())
    assert all(sha(data/k)==v for k,v in manifest['sha256'].items())
    train=[json.loads(x) for x in (data/'TRAIN.jsonl').read_text().splitlines()]
    dev=[json.loads(x) for x in (data/'DEV.jsonl').read_text().splitlines()]
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    engine.restore(model,checkpoint);del checkpoint
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    grouping=delta.get('grouping','semantic')
    object.__setattr__(model,'_expert_input',delta['input'])
    assert delta['input'] in ('schema','evidence')
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),expert_sha256=sha(args.experts),input=delta['input'],grouping=grouping,
          device=os.environ.get('CUDA_VISIBLE_DEVICES'),train_sha256=sha(data/'TRAIN.jsonl'),dev_sha256=sha(data/'DEV.jsonl'),trainable_parameters=0))
    sums=torch.zeros((3,model.config.hidden_size),dtype=torch.float64,device='cuda')
    energy=torch.zeros(3,dtype=torch.float64,device='cuda');counts=[0,0,0]
    for row in train:
        item=build(row,tok,grouping)
        context=engine.prepare(model,item,engine.Intervention('planned'))
        bank=item['expert_assignments'][0]
        vector=context['residuals'][0,bank].double()
        sums[bank]+=vector;energy[bank]+=vector.square().sum();counts[bank]+=1
    means=(sums/torch.tensor([max(1,n) for n in counts],device='cuda')[:,None]).float()
    object.__setattr__(model,'_residual_means',means)
    stats=[]
    for i,n in enumerate(counts):
        total=float(energy[i])/max(1,n);mean_energy=float(means[i].double().square().sum())
        stats.append(dict(bank=i,n=n,mean_energy=mean_energy,average_total_energy=total,centered_energy=max(0,total-mean_energy)))
    write(out/'MEANS.json',dict(stats=stats,mean_vectors=means.cpu().tolist(),
          tensor_sha256=hashlib.sha256(means.cpu().numpy().tobytes()).hexdigest(),fit_partition='TRAIN only'))
    totals=defaultdict(Counter)
    eval_rows=[('single',r) for r in dev]
    if args.composition_data:
        compositions=[json.loads(x) for x in Path(args.composition_data).read_text().splitlines()]
        assert all(r['split']=='DEV_COMPOSITION' for r in compositions)
        eval_rows += [('composition',r) for r in compositions]
    mapping={op:0 for op in SEMANTIC_GROUPS} if grouping=='shared' else SHUFFLED_GROUPS if grouping=='shuffled' else SEMANTIC_GROUPS
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for dataset,row in eval_rows:
            if dataset=='single':item=build(row,tok,grouping)
            else:
                item=items.tokenize_item(items.build_item(row,tok),tok)
                item['expert_assignments']=[mapping[row['operations_by_field'][field]] for field in item['schema_fields']]
            for mode in ('full','mean','centered','shared'):
                object.__setattr__(model,'_residual_edit',mode if mode!='shared' else 'full')
                intervention=engine.Intervention('shared' if mode=='shared' else 'planned')
                stream=engine.generate(model,tok,item,intervention,max_tokens=128 if dataset=='single' else 256)
                score=scoring.evaluate(stream['text'],row['arguments'],row['tool']['parameters'])
                f.write(json.dumps(dict(query_id=row['query_id'],dataset=dataset,operation=row.get('operation'),mode=mode,stream=stream,result=score),ensure_ascii=False)+'\n');f.flush()
                totals[dataset+'/'+mode].update(n=1,correct=score['raw_typed_exact'],valid=score['valid'])
    write(out/'READOUT.json',dict(counts=dict(totals),residual_stats=stats,seconds=time.monotonic()-started,
          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--composition-data')
    run(p.parse_args())
