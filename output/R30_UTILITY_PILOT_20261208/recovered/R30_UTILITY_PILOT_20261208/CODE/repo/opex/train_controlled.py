"""Matched frozen-backbone expert-input experiment on executable controlled data."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time
import torch
import transformers
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine,scoring
from .io_utils import write


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()


def balanced(rows,limit):
    pools=defaultdict(list)
    for r in rows:pools[r['operation']].append(r)
    result=[]
    for index in range(max(map(len,pools.values()))):
        for op in sorted(pools):
            if index<len(pools[op]):result.append(pools[op][index])
            if len(result)>=limit:return result
    return result


SEMANTIC_GROUPS={'copy_number':0,'add':1,'subtract':1,'percent':1,'date_iso':2,'lowercase':2}
SHUFFLED_GROUPS={'copy_number':1,'add':1,'subtract':0,'percent':2,'date_iso':2,'lowercase':1}


def assignments(row,fields,grouping):
    if grouping=='type':
        types={'number':1,'integer':1,'string':2}
        return [types[row['tool']['parameters'][field]['type']] for field in fields]
    if grouping=='shared':return [0]*len(fields)
    assert grouping in ('semantic','shuffled')
    mapping=SHUFFLED_GROUPS if grouping=='shuffled' else SEMANTIC_GROUPS
    return [mapping[row['operations_by_field'][field] if 'operations_by_field' in row else row['operation']] for field in fields]


def build(row,tok,grouping='semantic',interface='joint'):
    raw=items.build_item(row,tok)
    if interface!='joint':
        from .field_local_probe import target_prompt
        assert interface in ('target_single','target_pair') and len(row['arguments'])==1
        field=next(iter(row['arguments']))
        assert len(raw['schema_fields'])==(1 if interface=='target_single' else 2)
        raw['prompt']=target_prompt(raw['prompt'],field)
        raw['supervision_field_index']=raw['schema_fields'].index(field)
        raw['target_prefix_fields']=(raw['supervision_field_index'],)
    item=items.tokenize_item(raw,tok)
    item['expert_assignments']=assignments(row,item['schema_fields'],grouping)
    item['operation']=row['operation']
    return item


def intervention(item,route='planned',**kwargs):
    return engine.Intervention(route,prefix_fields=item.get('target_prefix_fields'),**kwargs)


def verify_interface(model,train,out):
    model.eval();selected={};report=[]
    for item in train:selected.setdefault(item.get('supervision_field_index',0),item)
    for index,item in sorted(selected.items()):
        model.zero_grad(set_to_none=True);iv=intervention(item)
        logits,_=engine.teacher(model,item,iv)
        with torch.no_grad():
            cached,_=engine.cached_logits(model,item,iv)
            rms=float((logits-cached).square().mean().sqrt()/logits.square().mean().sqrt().clamp_min(1e-9))
            agreement=float((logits.argmax(-1)==cached.argmax(-1)).float().mean())
        F.cross_entropy(logits,torch.tensor(item['answer_ids'],device=logits.device)).backward()
        gradients=[0.0 if e.weight.grad is None else float(e.weight.grad.norm()) for e in model.pyramid.experts]
        bank=item['expert_assignments'][index]
        assert gradients[bank]>0 and all(v==0 for i,v in enumerate(gradients) if i!=bank)
        assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('pyramid.experts'))
        assert rms<0.03,'Teacher/cache divergence exceeds the prior 3B numerical envelope'
        report.append(dict(query_id=item['query_id'],target_index=index,bank=bank,gradient_norms=gradients,
                           cached_relative_rms=rms,cached_argmax_agreement=agreement,prefix_fields=iv.prefix_fields))
    model.zero_grad(set_to_none=True);write(out/'INTERFACE_CHECK.json',report)


@torch.inference_mode()
def cache_context(model,batches,out):
    # Frozen base sees schema/request only, never target tokens or oracle routing.
    model.eval();cache={};started=time.monotonic()
    for batch in batches.values():
        for item in batch:
            ids=torch.tensor([item['prompt_ids']],device=model.device)
            hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,-1]
            cache[item['query_id']]=hidden.detach().cpu()
    torch.save(cache,out/'CONTEXT_CACHE.pt')
    write(out/'CONTEXT_CACHE.json',dict(n=len(cache),seconds=time.monotonic()-started,
          sha256=sha(out/'CONTEXT_CACHE.pt'),source='frozen base + fixed LoRA, no prefix, prompt final-token last-layer state'))
    object.__setattr__(model,'_contextual_cache',cache)


@torch.no_grad()
def fit_constant_gains(model,train,out):
    # Match the first-step residual scale of Adam on a normalized linear input:
    # delta(Wx) approximately equals lr * ||x||_1 * sign(gradient).
    # Later optimizer trajectories need not match. TRAIN features only.
    model.eval();totals=[0.0]*3;counts=[0]*3
    for item in train:
        context=engine.prepare(model,item,intervention(item))
        index=item.get('supervision_field_index',0);bank=item['expert_assignments'][index]
        totals[bank]+=float(context['expert_input'][index].abs().sum());counts[bank]+=1
    gains=[s/n if n else 1.0 for s,n in zip(totals,counts)]
    for expert,gain in zip(model.pyramid.experts,gains):expert.gain.fill_(gain)
    write(out/'CONSTANT_GAINS.json',dict(gains=gains,counts=counts,fit_partition='TRAIN',
          definition='Mean L1 norm of RMS-normalized frozen evidence states; approximate first Adam residual-step matching only'))


@torch.inference_mode()
def evaluate(model,tok,batch,path,modes=('planned',)):
    model.eval();totals=defaultdict(Counter)
    with path.open('x',encoding='utf-8') as f:
        for item in batch:
            for mode in modes:
                if mode=='planned':iv=intervention(item)
                elif mode=='shared':iv=intervention(item,'shared')
                elif mode=='no_prefix':iv=intervention(item,prefix='none')
                else:
                    index=item.get('supervision_field_index',0)
                    iv=intervention(item,field_overrides=((index,(item['expert_assignments'][index]+1)%3),))
                stream=engine.generate(model,tok,item,iv,max_tokens=128)
                result=scoring.evaluate(stream['text'],json.loads(item['answer']),item['schema_params'])
                row=dict(query_id=item['query_id'],family_id=item['family_id'],operation=item['operation'],mode=mode,stream=stream,result=result)
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                for key in (mode,mode+'/'+item['operation']):
                    totals[key].update(n=1,raw_typed_exact=result['raw_typed_exact'],raw_semantic=result['raw_semantic'],valid=result['valid'])
    return dict(totals)


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    assert not (out/'UPDATES.jsonl').exists()
    started=time.monotonic();data=Path(args.data)
    manifest=json.loads((data/'MANIFEST.json').read_text())
    assert manifest['version']=='controlled_ops_v1'
    assert all(sha(data/name)==digest for name,digest in manifest['sha256'].items())
    if args.calib_only:assert not args.composition_data,'CALIB-only fitting cannot evaluate composition DEV'
    splits=('TRAIN','CALIB') if args.calib_only else ('TRAIN','CALIB','DEV')
    raw={s:[json.loads(x) for x in (data/(s+'.jsonl')).read_text().splitlines()] for s in splits}
    paired_manifest=None
    if args.interface=='target_pair':
        assert args.calib_only and args.paired_data,'Paired training only uses TRAIN/CALIB'
        paired=Path(args.paired_data);paired_manifest=json.loads((paired/'MANIFEST.json').read_text())
        assert paired_manifest['version']=='controlled_local_train_v1'
        for split in splits:
            name=split+'.jsonl';assert sha(paired/name)==paired_manifest['sha256'][name]
            assert paired_manifest['source_sha256'][name]==manifest['sha256'][name]
            units=[json.loads(x) for x in (paired/name).read_text().splitlines()]
            assert len(units)==len(raw[split])
            assert all(a['query_id']==b['query_id'] and a['arguments']==b['arguments'] and a['operation']==b['operation'] for a,b in zip(units,raw[split]))
            raw[split]=units
    else:assert not args.paired_data
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    engine.restore(model,checkpoint);del checkpoint
    model.requires_grad_(False)
    engine.configure_experts(model,args.expert_form)
    for expert in model.pyramid.experts:
        expert.requires_grad_(True)
        torch.nn.init.zeros_(expert.weight)
    if args.grouping=='shared':
        for expert in model.pyramid.experts[1:]:expert.requires_grad_(False)
    elif args.grouping=='type':model.pyramid.experts[0].requires_grad_(False)
    object.__setattr__(model,'_expert_input',args.input)
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    params=[p for p in model.pyramid.experts.parameters() if p.requires_grad]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==sum(p.numel() for p in params)
    batch={s:[build(r,tok,args.grouping,args.interface) for r in (balanced(rr,args.eval_limit) if s!='TRAIN' else rr)] for s,rr in raw.items()}
    if args.input=='contextual':cache_context(model,batch,out)
    if args.expert_form=='constant':fit_constant_gains(model,batch['TRAIN'],out)
    write(out/'LOADED.json',dict(input=args.input,base_checkpoint=args.checkpoint,base_sha256=sha(args.checkpoint),
          trainable_parameters=sum(p.numel() for p in params),trainable_names=[n for n,p in model.named_parameters() if p.requires_grad],
          torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),cuda=torch.version.cuda,
          gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),dtype=str(model.dtype),manifest=manifest,paired_manifest=paired_manifest,args=vars(args)))
    with torch.no_grad():
        first=batch['TRAIN'][0]
        a,_=engine.teacher(model,first,intervention(first))
        b,_=engine.teacher(model,first,intervention(first,'shared'))
        assert torch.equal(a,b),'Zero residual must exactly equal shared path'
    if args.verify_interface:verify_interface(model,batch['TRAIN'],out)
    baseline={} if args.calib_only else evaluate(model,tok,batch['DEV'],out/'BASELINE_DEV.jsonl',('planned','no_prefix'))
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=0.01)
    rng=random.Random(args.seed);torch.manual_seed(args.seed)
    order=list(range(len(batch['TRAIN'])))
    batches=[]
    for epoch in range(args.epochs):
        rng.shuffle(order)
        batches.extend((epoch+1,order[i:i+args.batch]) for i in range(0,len(order),args.batch))
    if args.steps:batches=batches[:args.steps]
    write(out/'ORDER.json',dict(query_ids=[[batch['TRAIN'][i]['query_id'] for i in ix] for _,ix in batches]))
    validation=[];shared_losses={}
    with (out/'UPDATES.jsonl').open('x') as f:
        for step,(epoch,indices) in enumerate(batches,1):
            model.train();optimizer.zero_grad(set_to_none=True)
            lr=args.lr*min(1,step/max(1,0.05*len(batches)))*(0.2+0.8*(1+math.cos(math.pi*step/len(batches)))/2)
            for group in optimizer.param_groups:group['lr']=lr
            losses=[];references=[]
            for index in indices:
                item=batch['TRAIN'][index]
                if args.log_shared_ce and item['query_id'] not in shared_losses:
                    with torch.no_grad():
                        reference,_=engine.teacher(model,item,intervention(item,'shared'))
                        truth=torch.tensor(item['answer_ids'],device=reference.device)
                        shared_losses[item['query_id']]=float(F.cross_entropy(reference,truth))
                if args.log_shared_ce:references.append(shared_losses[item['query_id']])
                logits,_=engine.teacher(model,item,intervention(item))
                targets=torch.tensor(item['answer_ids'],device=logits.device)
                loss=F.cross_entropy(logits,targets)
                (loss/len(indices)).backward();losses.append(float(loss.detach()))
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.0))
            assert math.isfinite(norm) and norm>0 and all(math.isfinite(x) for x in losses)
            optimizer.step()
            row=dict(step=step,epoch=epoch,loss=sum(losses)/len(losses),grad_norm_before_clip=norm,lr=lr,seconds=time.monotonic()-started)
            if references:row['shared_ce_same_batch']=sum(references)/len(references)
            f.write(json.dumps(row)+'\n');f.flush()
            if step==1:write(out/'FIRST_UPDATE.json',row)
            if step==len(batches) or batches[step][0]!=epoch:
                scores=evaluate(model,tok,batch['CALIB'],out/f'CALIB_STEP{step}.jsonl')
                validation.append(dict(step=step,scores=scores))
                torch.save(dict(experts=model.pyramid.experts.state_dict(),input=args.input,step=step,
                                expert_form=args.expert_form,interface=args.interface,
                                base_checkpoint=args.checkpoint,seed=args.seed,grouping=args.grouping,
                                group_map={'number':1,'integer':1,'string':2} if args.grouping=='type' else SHUFFLED_GROUPS if args.grouping=='shuffled' else {op:0 for op in SEMANTIC_GROUPS} if args.grouping=='shared' else SEMANTIC_GROUPS,
                                definition='controlled grouping; pure LM; RMS input'),out/f'checkpoint_{step}.pt')
    final={} if args.calib_only else evaluate(model,tok,batch['DEV'],out/'FINAL_DEV.jsonl',('planned','shared','swapped','no_prefix'))
    write(out/'READOUT.json',dict(baseline=baseline,final=final,validation=validation,steps=len(batches),dev_evaluated=not args.calib_only,
          checkpoint_sha256={p.name:sha(p) for p in out.glob('checkpoint_*.pt')},
          seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    if args.composition_data:
        from .eval_composition import evaluate_records
        compositions=[json.loads(x) for x in Path(args.composition_data).read_text().splitlines()]
        evaluate_records(model,tok,compositions,args.grouping,out/'composition')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--input',choices=['schema','evidence','contextual'],required=True)
    p.add_argument('--grouping',choices=['semantic','shuffled','shared','type'],default='semantic')
    p.add_argument('--expert-form',choices=['dense','constant'],default='dense')
    p.add_argument('--composition-data')
    p.add_argument('--calib-only',action='store_true')
    p.add_argument('--interface',choices=['joint','target_single','target_pair'],default='joint')
    p.add_argument('--paired-data')
    p.add_argument('--verify-interface',action='store_true')
    p.add_argument('--seed',type=int,default=20261208);p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--steps',type=int,default=0);p.add_argument('--eval-limit',type=int,default=144)
    p.add_argument('--log-shared-ce',action='store_true')
    run(p.parse_args())
