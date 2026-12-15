"""Frozen expert execution with input-only bag/contextual routing classifiers."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine,scoring
from .io_utils import write
from .train_controlled import sha,SEMANTIC_GROUPS


def context_query(item,field):
    return item['prompt']+'\nDetermine the operation needed for parameter '+json.dumps(field)+'. Choose copy, arithmetic, or formatting. Operation:'


@torch.no_grad()
def extract(model,tok,records):
    metadata=[];bag=[];contextual=[];bag_seconds=0.0;contextual_seconds=0.0
    for row in records:
        item=items.tokenize_item(items.build_item(row,tok),tok)
        tick=time.monotonic()
        state=engine.prepare(model,item,engine.Intervention('shared'))['states'].float().cpu()
        bag_seconds+=time.monotonic()-tick
        operations=row.get('operations_by_field') or {item['schema_fields'][0]:row['operation']}
        for i,field in enumerate(item['schema_fields']):
            bag.append(state[i])
            tick=time.monotonic()
            prompt=context_query(item,field)
            ids=tok(prompt,add_special_tokens=False,return_tensors='pt')['input_ids'].to(model.device)
            hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,-1]
            contextual.append(hidden.float().cpu())
            contextual_seconds+=time.monotonic()-tick
            metadata.append(dict(query_id=row['query_id'],field=field,target=SEMANTIC_GROUPS[operations[field]]))
    def norm(values):
        x=torch.stack(values)
        return x/x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)
    return dict(metadata=metadata,bag=norm(bag),contextual=norm(contextual),
                targets=torch.tensor([m['target'] for m in metadata]),
                extraction_seconds=dict(bag=bag_seconds,contextual=contextual_seconds))


def classification(pred,target):
    matrix=torch.zeros(3,3,dtype=torch.long)
    for gold,guess in zip(target.tolist(),pred.tolist()):matrix[gold,guess]+=1
    f1=[]
    for k in range(3):
        tp=int(matrix[k,k]);den=int(matrix[k,:].sum()+matrix[:,k].sum())
        f1.append(2*tp/den if den else 0.0)
    return dict(n=len(target),correct=int((pred==target).sum()),macro_f1=sum(f1)/3,confusion=matrix.tolist(),per_class_f1=f1)


def fit(features,kind,args,out):
    x,y=features['TRAIN'][kind],features['TRAIN']['targets']
    vx,vy=features['CALIB'][kind],features['CALIB']['targets']
    head=torch.nn.Linear(x.shape[1],3)
    torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=0.01)
    rng=random.Random(args.seed);indices=list(range(len(x)))
    best=-1;best_state=None;best_epoch=None;history=[]
    for epoch in range(1,101):
        rng.shuffle(indices);losses=[]
        for start in range(0,len(indices),64):
            idx=indices[start:start+64]
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(x[idx]),y[idx]);loss.backward();opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():score=classification(head(vx).argmax(-1),vy)
        history.append(dict(epoch=epoch,train_ce=sum(losses)/len(losses),calib=score))
        if score['correct']>best:
            best=score['correct'];best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best_state);head.eval()
    torch.save(dict(head=best_state,kind=kind,epoch=best_epoch,seed=args.seed),out/('ROUTER_'+kind+'.pt'))
    predictions={};scores={}
    with torch.no_grad():
        for split,data in features.items():
            pred=head(data[kind]).argmax(-1)
            scores[split]=classification(pred,data['targets'])
            predictions[split]={(m['query_id'],m['field']):int(p) for m,p in zip(data['metadata'],pred)}
    write(out/('CLASSIFICATION_'+kind+'.json'),dict(selected_epoch=best_epoch,history=history,scores=scores,
          parameters=sum(p.numel() for p in head.parameters()),selection='CALIB correct, earliest tie'))
    return predictions,scores


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();data=Path(args.data)
    manifest=json.loads((data/'MANIFEST.json').read_text())
    assert all(sha(data/k)==v for k,v in manifest['sha256'].items())
    records={s:[json.loads(x) for x in (data/(s+'.jsonl')).read_text().splitlines()] for s in ('TRAIN','CALIB','DEV')}
    records['COMPOSITION']=[json.loads(x) for x in Path(args.composition_data).read_text().splitlines()]
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,checkpoint);del checkpoint
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['input']=='evidence' and delta.get('grouping','semantic')=='semantic'
    model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    model.requires_grad_(False);model.eval()
    object.__setattr__(model,'_expert_input','evidence')
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
          manifest=manifest,composition_sha256=sha(args.composition_data),trainable_model_parameters=0))
    tick=time.monotonic();features={s:extract(model,tok,rr) for s,rr in records.items()}
    feature_seconds=time.monotonic()-tick
    torch.save(features,out/'FEATURES.pt')
    write(out/'FEATURES.json',dict(seconds=feature_seconds,sha256=sha(out/'FEATURES.pt'),counts={s:len(f['metadata']) for s,f in features.items()},
          timing_by_split={s:f['extraction_seconds'] for s,f in features.items()},
          input_contract='schema/request/target field only; operation labels stored separately as targets'))
    predictions={};classification_scores={}
    for kind in ('bag','contextual'):
        predictions[kind],classification_scores[kind]=fit(features,kind,args,out)
    totals=defaultdict(Counter)
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for split in ('DEV','COMPOSITION'):
            gold={(m['query_id'],m['field']):m['target'] for m in features[split]['metadata']}
            for row in records[split]:
                item=items.tokenize_item(items.build_item(row,tok),tok)
                oracle=None
                for route in ('oracle','bag','contextual'):
                    assignments=[gold[row['query_id'],field] if route=='oracle' else predictions[route][split][row['query_id'],field] for field in item['schema_fields']]
                    item['expert_assignments']=assignments
                    stream=engine.generate(model,tok,item,engine.Intervention('planned'),max_tokens=128 if split=='DEV' else 256)
                    if route=='oracle':oracle=(assignments,stream['text'])
                    elif assignments==oracle[0]:assert stream['text']==oracle[1]
                    result=scoring.evaluate(stream['text'],row['arguments'],row['tool']['parameters'])
                    f.write(json.dumps(dict(split=split,query_id=row['query_id'],route=route,assignments=assignments,stream=stream,result=result),ensure_ascii=False)+'\n');f.flush()
                    totals[split+'/'+route].update(n=1,correct=result['raw_typed_exact'],valid=result['valid'])
    write(out/'READOUT.json',dict(classification=classification_scores,counts=dict(totals),feature_seconds=feature_seconds,
          seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','composition-data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--seed',type=int,default=20261208)
    run(p.parse_args())
