"""Matched constant-adapter training on operation and preservation coverage controls."""
import argparse
from collections import Counter,defaultdict
import json
import math
import os
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine
from .field_local_probe import target_prompt
from .native_field_plan import native_plan_bank
from .train_controlled import sha,intervention,verify_interface,fit_constant_gains
from .utility_labels import pilot_rows,strict_correct
from .io_utils import write


def build(row,tok,group):
    raw=items.build_item(row,tok);field=row['target_field'];assert set(row['arguments'])=={field}
    index=raw['schema_fields'].index(field);raw['prompt']=target_prompt(raw['prompt'],field)
    raw['supervision_field_index']=index;raw['target_prefix_fields']=(index,)
    item=items.tokenize_item(raw,tok)
    item['expert_assignments']=[native_plan_bank(row['tool']['parameters'][f],group,True) for f in item['schema_fields']]
    assert item['expert_assignments'][index]==(0 if group=='shared' else native_plan_bank(row['tool']['parameters'][field],'type',True))>=0
    item['operation']=row['demand_subtype'];return item


@torch.inference_mode()
def evaluate_scope(model,tok,batch,path):
    model.eval();counts=defaultdict(Counter)
    with path.open('x',encoding='utf-8') as f:
        for item in batch:
            field=item['schema_fields'][item['supervision_field_index']];gold=json.loads(item['answer'])
            assert set(gold)=={field}
            stream=engine.generate(model,tok,item,intervention(item),max_tokens=128)
            correct=strict_correct(stream['text'],field,gold[field])
            f.write(json.dumps(dict(query_id=item['query_id'],field=field,operation=item['operation'],stream=stream,strict_correct=correct),ensure_ascii=False)+'\n');f.flush()
            for key in ('all',item['operation']):counts[key].update(n=1,strict_correct=correct,caps=not stream['terminated'])
    return dict(counts)


def run(args):
    if args.deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True)
    started=time.monotonic();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);data=Path(args.data)
    manifest=json.loads((data/'MANIFEST.json').read_text());assert manifest['version']=='scope_train_v1'
    rows={}
    for split,name in [('TRAIN',args.condition+'_TRAIN'),('CALIB','CALIB'),('CORE','CORE_TRAIN')]:
        path=data/(name+'.jsonl');assert sha(path)==manifest['sha256'][path.name]
        rows[split]=list(map(json.loads,path.read_text().splitlines()))
    assert len(rows['TRAIN'])==2880 and len(rows['CALIB'])==288 and len(rows['CORE'])==1728
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    model.requires_grad_(False);engine.configure_experts(model,'constant')
    for i,expert in enumerate(model.pyramid.experts):
        expert.requires_grad_(i==0 if args.grouping=='shared' else i in (1,2));torch.nn.init.zeros_(expert.weight)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True);object.__setattr__(model,'_copy_enabled',False)
    params=[p for p in model.pyramid.experts.parameters() if p.requires_grad]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==sum(p.numel() for p in params)==(3072 if args.grouping=='shared' else 6144)
    batch={s:[build(r,tok,args.grouping) for r in (pilot_rows(rr) if args.steps and s=='CALIB' else rr)] for s,rr in rows.items()}
    if args.gains:
        source=Path(args.gains);meta=json.loads(source.read_text());source_meta=json.loads((source.parent/'LOADED.json').read_text())
        assert source_meta['core_sha256']==manifest['sha256']['CORE_TRAIN.jsonl'] and source_meta['grouping']==args.grouping
        for expert,gain in zip(model.pyramid.experts,meta['gains']):expert.gain.fill_(gain)
        write(out/'CONSTANT_GAINS.json',dict(meta,reused_from=str(source),source_sha256=sha(source)))
    else:fit_constant_gains(model,batch['CORE'],out)
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),manifest_sha256=sha(data/'MANIFEST.json'),core_sha256=manifest['sha256']['CORE_TRAIN.jsonl'],
        train_sha256=manifest['sha256'][args.condition+'_TRAIN.jsonl'],calib_sha256=manifest['sha256']['CALIB.jsonl'],condition=args.condition,grouping=args.grouping,
        seed=args.seed,lr=args.lr,trainable_parameters=sum(p.numel() for p in params),device=os.environ.get('CUDA_VISIBLE_DEVICES'),args=vars(args),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        counts={s:len(v) for s,v in batch.items()},tokens={s:dict(prompt=sum(len(i['prompt_ids']) for i in v),answer=sum(len(i['answer_ids']) for i in v)) for s,v in batch.items()}))
    with torch.no_grad():
        a,_=engine.teacher(model,batch['TRAIN'][0],intervention(batch['TRAIN'][0]));b,_=engine.teacher(model,batch['TRAIN'][0],intervention(batch['TRAIN'][0],'shared'))
        assert torch.equal(a,b)
    if args.verify_interface:verify_interface(model,batch['TRAIN'],out)
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.01);rng=random.Random(args.seed);torch.manual_seed(args.seed)
    indices=list(range(2880));batches=[]
    for epoch in (1,2):
        rng.shuffle(indices);batches.extend((epoch,indices[i:i+8]) for i in range(0,len(indices),8))
    assert len(batches)==720
    if args.steps:batches=batches[:args.steps]
    write(out/'ORDER.json',dict(indices=[ix for _,ix in batches],query_ids=[[batch['TRAIN'][i]['query_id'] for i in ix] for _,ix in batches]))
    validation=[]
    with (out/'UPDATES.jsonl').open('x',encoding='utf-8') as f:
        for step,(epoch,ix) in enumerate(batches,1):
            model.train();optimizer.zero_grad(set_to_none=True)
            # Pilot uses the exact first two steps of the full schedule.
            lr=args.lr*min(1,step/36)*(0.2+0.8*(1+math.cos(math.pi*step/720))/2)
            for group in optimizer.param_groups:group['lr']=lr
            losses=[]
            for index in ix:
                item=batch['TRAIN'][index];logits,_=engine.teacher(model,item,intervention(item))
                truth=torch.tensor(item['answer_ids'],device=logits.device);loss=F.cross_entropy(logits,truth)
                (loss/len(ix)).backward();losses.append(float(loss.detach()))
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.0));assert math.isfinite(norm) and norm>0 and all(math.isfinite(v) for v in losses)
            optimizer.step();update=dict(step=step,epoch=epoch,loss=sum(losses)/len(losses),lr=lr,grad_norm_before_clip=norm,seconds=time.monotonic()-started)
            f.write(json.dumps(update)+'\n');f.flush()
            if step==1:write(out/'FIRST_UPDATE.json',update)
            if step==len(batches) or batches[step][0]!=epoch:
                scores=evaluate_scope(model,tok,batch['CALIB'],out/f'CALIB_STEP{step}.jsonl');validation.append(dict(step=step,scores=scores))
                torch.save(dict(experts=model.pyramid.experts.state_dict(),expert_form='constant',input='evidence',interface='target_scope',grouping=args.grouping,
                    seed=args.seed,step=step,condition=args.condition,base_checkpoint=args.checkpoint),out/f'checkpoint_{step}.pt')
    write(out/'READOUT.json',dict(validation=validation,steps=len(batches),dev_evaluated=False,seconds=time.monotonic()-started,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,checkpoint_sha256={p.name:sha(p) for p in out.glob('checkpoint_*.pt')}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--condition',choices=['A','B','C'],required=True);p.add_argument('--grouping',choices=['shared','type'],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--lr',type=float,required=True)
    p.add_argument('--steps',type=int,default=0);p.add_argument('--gains');p.add_argument('--verify-interface',action='store_true')
    p.add_argument('--deterministic',action='store_true');run(p.parse_args())
