"""Checkpoint-only mechanism and intervention study. Never trains or reads TEST."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import torch
import transformers
import platform
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from operation_pyramid import items, objective, runtime as legacy, scoring
from . import engine
from .io_utils import write

MODES = {
    "A": engine.Intervention(prefix="none"),
    "shared_fields": engine.Intervention("shared"),
    "soft": engine.Intervention("soft"),
    "predicted": engine.Intervention("predicted"),
    "gold_legacy": engine.Intervention("gold_legacy"),
    "gold_router": engine.Intervention("gold_router"),
    "infer": engine.Intervention("force_infer"),
    "inclusion": engine.Intervention("force_inclusion"),
    "transform": engine.Intervention("force_transform"),
    "gold_quarter": engine.Intervention("gold_legacy", scale=0.25),
    "zero": engine.Intervention(prefix="zero"),
    "masked": engine.Intervention(prefix="masked"),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def select_panel(records, limit):
    # Round-robin action coverage, deterministic input ID hashes, unique IDs.
    pools = {c: [] for c in legacy.CLASSES}
    for row in sorted(records, key=lambda x: hashlib.sha256(x["query_id"].encode()).hexdigest()):
        it = items.build_item(row, None)
        present = {legacy.CLASSES[x] for x in engine.gold_classes(it, "router")}
        for cls in present:
            pools[cls].append(row)
    selected, seen = [], set()
    cursors = {c: 0 for c in pools}
    while len(selected) < limit:
        changed = False
        for cls, pool in pools.items():
            while cursors[cls] < len(pool) and pool[cursors[cls]]["query_id"] in seen:
                cursors[cls] += 1
            if cursors[cls] < len(pool):
                row = pool[cursors[cls]]
                cursors[cls] += 1
                selected.append(row); seen.add(row["query_id"]); changed = True
                if len(selected) == limit:
                    break
        if not changed:
            break
    return selected


def comparison(a, b):
    d = (a.float()-b.float()).abs()
    return dict(max_abs=float(d.max()), rms=float(d.square().mean().sqrt()),
                relative_rms=float(d.square().mean().sqrt() / a.float().square().mean().sqrt().clamp_min(1e-8)),
                argmax_agreement=float((a.argmax(-1)==b.argmax(-1)).float().mean()))


def gradient_matrix(model, item, route):
    logits, aux = engine.teacher(model, item, engine.Intervention(route))
    targets = torch.tensor(item["answer_ids"], device=logits.device)
    losses = {"answer":F.cross_entropy(logits,targets),
              "router":objective.router_loss(model,item,aux["router"])[0],
              "presence":objective.inclusion_loss(model,item,aux["inclusion"])[0],
              "binding":objective.bind_loss(item,aux["attention"])}
    copy_ce, copy_gate, _ = objective.copy_align_loss(model,item,aux)
    losses.update(copy_target=copy_ce,copy_activation=copy_gate)
    losses.update({"value_"+k:v for k,v in objective.expert_loss(item,logits,targets).items()})
    groups = {}
    for li,layer in enumerate(model.model.layers):
        for name in ("q_proj","v_proj"):
            proj=getattr(layer.self_attn,name)
            groups.setdefault('lora',[]).extend([proj.a,proj.b])
    for name,module in model.pyramid.named_children():
        if name=='experts':
            for expert,sub in zip(legacy.EXPERTS,module):
                groups['expert_'+expert]=list(sub.parameters())
        else:
            groups[name]=list(module.parameters())
    groups['copy_mix']=[model.pyramid.copy_mix]
    flat=[p for group in groups.values() for p in group]
    out={}
    for name,loss in losses.items():
        if not loss.requires_grad:
            out[name]={'loss':float(loss),'norms':{g:0.0 for g in groups}};continue
        gradients=torch.autograd.grad(loss,flat,retain_graph=True,allow_unused=True)
        offset=0;norms={}
        for group,params in groups.items():
            values=gradients[offset:offset+len(params)];offset+=len(params)
            norms[group]=math.sqrt(sum(float(g.float().square().sum()) for g in values if g is not None))
        out[name]={'loss':float(loss.detach()),'norms':norms}
        del gradients
    return out


def value_positions(item,tok):
    # Exact serialized value spans; excludes intervening commas and next keys.
    answer=json.loads(item['answer'])
    text='{';regions={}
    for i,(field,value) in enumerate(answer.items()):
        text+=(', ' if i else '')+json.dumps(field,ensure_ascii=False)+': '
        start=len(text);text+=json.dumps(value,ensure_ascii=False)
        regions[field]=(start,len(text))
    text+='}'
    assert text==item['answer']
    offsets=tok(text,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
    return {f:[i for i,(a,b) in enumerate(offsets) if a<end and b>start] for f,(start,end) in regions.items()}


@torch.no_grad()
def field_matrix(model,item,tok):
    positions_by_field=value_positions(item,tok)
    baseline,aux=engine.teacher(model,item,engine.Intervention('shared'))
    targets=torch.tensor(item['answer_ids'],device=baseline.device)
    base_ce=F.cross_entropy(baseline,targets,reduction='none')
    rows=[]
    for index,field in enumerate(item['schema_fields']):
        positions=positions_by_field.get(field,[])
        if not positions:continue
        idx=torch.tensor(positions,device=baseline.device)
        for expert,name in enumerate(legacy.EXPERTS):
            logits,changed=engine.teacher(model,item,engine.Intervention('shared',field_overrides=((index,expert),)))
            ce=F.cross_entropy(logits,targets,reduction='none')
            mix=engine.mixed_distribution(model,changed['answer_hidden'],logits,changed)
            mix_ce=-mix.gather(-1,targets[:,None]).squeeze(-1).clamp_min(1e-30).log()
            rows.append(dict(field=field,expert=name,action=item['labels'].get(field,{}).get('action'),
                             tokens=len(positions),base_nll=float(base_ce[idx].mean()),
                             nll=float(ce[idx].mean()),mixed_nll=float(mix_ce[idx].mean()),
                             token_argmax_accuracy=float((logits[idx].argmax(-1)==targets[idx]).float().mean())))
    return dict(query_id=item['query_id'],family_id=item['family_id'],rows=rows)


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    assert not (out/'RESULTS.jsonl').exists(), 'Never overwrite an existing run'
    records=[json.loads(x) for x in Path(args.data).read_text(encoding='utf-8').splitlines()]
    assert Path(args.data).name=='DEV.jsonl', 'Diagnostic panel restricted to DEV'
    selected=select_panel(records,args.limit)
    write(out/'PANEL.json',{'query_ids':[r['query_id'] for r in selected],
                          'data_sha256':sha(args.data),'selection':'round-robin action / sha256(query_id)',
                          'purpose':'coverage diagnostic, not natural-distribution estimate'})
    started=time.monotonic()
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
    engine.install(model)
    object.__setattr__(model,'_arm',args.arm)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    engine.restore(model,checkpoint);del checkpoint
    model.eval()
    batch=[items.tokenize_item(items.build_item(r,tok),tok) for r in selected]
    route='gold_legacy' if args.arm=='experts' else 'soft'
    write(out/'LOADED.json',{'checkpoint':args.checkpoint,'checkpoint_sha256':sha(args.checkpoint),
                            'model':args.model,'torch':torch.__version__,
                            'python':platform.python_version(),'transformers':transformers.__version__,
                            'cuda':torch.version.cuda,'dtype':str(model.dtype),
                            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                            'attention_implementation':model.config._attn_implementation,
                            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
                            'memory_allocated':torch.cuda.memory_allocated()})
    checks=[]
    for it in batch[:2]:
        with torch.no_grad():
            logits,aux=engine.teacher(model,it,engine.Intervention(route))
            old,_=legacy.build_inputs(model,it,specialize=args.arm=='experts')
            cached,mixed=engine.cached_logits(model,it,engine.Intervention(route))
            expected=engine.mixed_distribution(model,aux['answer_hidden'],logits,aux)
            checks.append({'query_id':it['query_id'],'legacy_teacher':comparison(logits,old),
                           'cached_teacher':comparison(logits,cached),'mixed':comparison(expected,mixed)})
    # Exact one-item generation replay: verifies that baseline semantics did not change.
    with torch.no_grad():
        old=legacy.generate(model,tok,batch[0],512,[tok.eos_token_id])
        new=engine.generate(model,tok,batch[0],MODES['A'])
    equal=old['text']==new['text'] and old['terminated']==new['terminated']
    preflight={'parity':checks,'legacy_generation_equal':equal,'gradient_matrices':[]}
    if not equal:
        preflight['legacy_output']=old['text'];preflight['new_output']=new['text']
    for it in batch[:args.grad_items]:
        preflight['gradient_matrices'].append({'query_id':it['query_id'],
                                               'loss_by_module':gradient_matrix(model,it,route)})
    write(out/'PREFLIGHT.json',preflight)
    assert equal,'Legacy generation replay diverged'
    assert all(c['legacy_teacher']['max_abs']<1e-5 for c in checks),'Teacher interface changed'
    # BF16 cached/full GEMM paths need not be bitwise equal; save all errors.
    assert all(c['cached_teacher']['relative_rms']<0.02 for c in checks),'Large cache/teacher discrepancy'
    if args.field_items:
        with (out/'FIELD_MATRIX.jsonl').open('w',encoding='utf-8') as f:
            for it in batch[:args.field_items]:
                f.write(json.dumps(field_matrix(model,it,tok),ensure_ascii=False)+'\n');f.flush()
    totals={}
    with (out/'RESULTS.jsonl').open('w',encoding='utf-8') as f:
        for it,rec in zip(batch,selected):
            for name in args.modes.split(','):
                tick=time.monotonic()
                intervention=MODES[name]
                with torch.no_grad():
                    logits,aux=engine.teacher(model,it,intervention)
                    targets=torch.tensor(it['answer_ids'],device=logits.device)
                    ce=F.cross_entropy(logits,targets,reduction='none')
                    per_field={field:float(ce[torch.tensor([i for i,owner in enumerate(it['scope_fields']) if owner==j],device=ce.device,dtype=torch.long)].mean())
                               for j,field in enumerate(it['schema_fields']) if j in it['scope_fields']}
                    generated=engine.generate(model,tok,it,intervention,max_tokens=args.max_tokens)
                result=scoring.evaluate(generated['text'],rec['arguments'],rec['tool']['parameters'])
                parsed=scoring.parse_output(generated['text'])
                filtered={k:v for k,v in (parsed or {}).items() if k in rec['arguments']}
                filtered_ok=parsed is not None and scoring.evaluate(json.dumps(filtered),rec['arguments'],rec['tool']['parameters'])['semantic']
                row={'query_id':it['query_id'],'family_id':it['family_id'],'mode':name,
                     'loss':float(ce.mean()),'field_nll':per_field,'stream':generated,'result':result,
                     'schema_fields':it['schema_fields'],'labels':it['labels'],
                     'state_norms':aux['states'].float().norm(dim=-1).tolist(),
                     'expert_residual_norms':aux['residuals'].float().norm(dim=-1).tolist(),
                     'oracle_filter_semantic':filtered_ok,'seconds':time.monotonic()-tick}
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                d=totals.setdefault(name,dict(n=0,semantic=0,valid=0,filtered=0))
                d['n']+=1;d['semantic']+=result['semantic'];d['valid']+=result['valid'];d['filtered']+=filtered_ok
    write(out/'READOUT.json',{'counts':totals,'seconds':time.monotonic()-started,
                             'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
    print(json.dumps({'out':str(out),'counts':totals}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('model','checkpoint','data','out'):p.add_argument('--'+x,required=True)
    p.add_argument('--arm',choices=['shared','experts'],required=True)
    p.add_argument('--limit',type=int,default=16)
    p.add_argument('--grad-items',type=int,default=2)
    p.add_argument('--field-items',type=int,default=0)
    p.add_argument('--max-tokens',type=int,default=512)
    p.add_argument('--modes',default='A,shared_fields,soft,predicted,gold_legacy,infer,inclusion,transform')
    run(p.parse_args())
