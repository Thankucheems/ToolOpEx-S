"""Input-only target demand features and CALIB-selected linear heads."""
import argparse
from collections import Counter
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
from .native_field_plan import inference_raw,native_plan_bank
from .router_probe import classification
from .train_controlled import sha,SEMANTIC_GROUPS
from .io_utils import write


def feature_raw(row,tok,field):
    raw=inference_raw(row,tok,field)
    raw['prompt']+='\nFor this parameter, choose no adapter, arithmetic, or date/lowercase conversion. Decision:'
    return raw


def compatible_bank(pred,spec):
    allowed=native_plan_bank(spec,'semantic',True)
    return pred if pred in (1,2) and pred==allowed else -1


@torch.no_grad()
def extract(model,tok,records):
    meta=[];bag=[];context=[];timing=Counter()
    for row,field,target,subtype in records:
        raw=feature_raw(row,tok,field);item=items.tokenize_item(raw,tok);index=item['schema_fields'].index(field)
        assert item['answer']=='{}' and item['labels']=={} and item['fields']==[]
        tick=time.monotonic();state=engine.prepare(model,item,engine.Intervention('shared'))['states'][index]
        bag.append(state.float().cpu());timing['bag_seconds']+=time.monotonic()-tick
        tick=time.monotonic();ids=torch.tensor([item['prompt_ids']],device=model.device)
        hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,-1]
        context.append(hidden.float().cpu());timing['contextual_seconds']+=time.monotonic()-tick
        spec=row['tool']['parameters'][field]
        meta.append(dict(query_id=row['query_id'],field=field,target=target,subtype=subtype,
                         family_id=row['family_id'],type=spec['type'],target_index=index))
    def norm(xs):
        x=torch.stack(xs);return x/x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)
    return dict(metadata=meta,bag=norm(bag),contextual=norm(context),targets=torch.tensor([m['target'] for m in meta]),timing=dict(timing))


def fit(features,kind,seed,out):
    x,y=features['TRAIN'][kind],features['TRAIN']['targets'];vx,vy=features['CALIB'][kind],features['CALIB']['targets']
    head=torch.nn.Linear(x.shape[1],3);torch.nn.init.zeros_(head.weight);torch.nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=0.01)
    rng=random.Random(seed);indices=list(range(len(x)));history=[];best=-1
    for epoch in range(1,101):
        rng.shuffle(indices);losses=[]
        for start in range(0,len(indices),64):
            idx=indices[start:start+64];opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(x[idx]),y[idx]);loss.backward();opt.step();losses.append(float(loss.detach()))
        with torch.no_grad():score=classification(head(vx).argmax(-1),vy)
        history.append(dict(epoch=epoch,train_ce=sum(losses)/len(losses),calib=score))
        if score['macro_f1']>best:
            best=score['macro_f1'];selected_epoch=epoch;state={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(state);head.eval();name=kind+'_'+str(seed)
    torch.save(dict(head=state,kind=kind,seed=seed,selected_epoch=selected_epoch),out/(name+'.pt'))
    scores={}
    with (out/(name+'_PREDICTIONS.jsonl')).open('x',encoding='utf-8') as f,torch.no_grad():
        for split,data in features.items():
            logits=head(data[kind]);pred=logits.argmax(-1);labelled=data['targets']>=0
            scores[split]=classification(pred[labelled],data['targets'][labelled]) if labelled.any() else {'n':len(pred),'labels_available':False}
            subtypes={}
            for subtype in sorted({m['subtype'] for m in data['metadata']}):
                ix=[i for i,m in enumerate(data['metadata']) if m['subtype']==subtype and m['target']>=0]
                if ix:subtypes[subtype]=classification(pred[ix],data['targets'][ix])
            scores[split]['subtypes']=subtypes
            for m,p,ls in zip(data['metadata'],pred.tolist(),logits.tolist()):
                f.write(json.dumps(dict(m,split=split,prediction=p,bank=compatible_bank(p,{'type':m['type']}),logits=ls),ensure_ascii=False)+'\n')
    report=dict(selected_epoch=selected_epoch,selection='CALIB macro-F1, earliest tie',seed=seed,kind=kind,scores=scores,history=history,
                parameters=sum(p.numel() for p in head.parameters()),sha256=sha(out/(name+'.pt')))
    write(out/(name+'_READOUT.json'),report)
    return {k:v for k,v in report.items() if k!='history'}


def read(path):return list(map(json.loads,Path(path).read_text().splitlines()))


def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();data=Path(args.data)
    manifest=json.loads((data/'MANIFEST.json').read_text());assert manifest['version'] in ('demand_scope_v1','demand_scope_v2') and manifest['revision']==1
    assert all(sha(data/name)==h for name,h in manifest['sha256'].items())
    records={s:[(r,r['target_field'],r['demand_class'],r['demand_subtype']) for r in read(data/(s+'.jsonl'))] for s in ('TRAIN','CALIB','DEV')}
    records['SCHEMA']=[(r,r['target_field'],SEMANTIC_GROUPS[r['operation']],r['operation']) for r in read(args.schema_data)]
    for name,path in [('COMPOSITION',args.composition_data),('BINDING',args.binding_data)]:
        records[name]=[(r,k,SEMANTIC_GROUPS[op],op) for r in read(path) for k,op in r['operations_by_field'].items()]
    panel=json.loads(Path(args.panel).read_text());assert sha(args.native_data)==panel['data_sha256']
    source={r['query_id']:r for r in read(args.native_data)}
    reference={r['query_id']:r for r in read(args.reference) if r['mode']=='shared_lm'}
    records['NATIVE']=[]
    for q in panel['query_ids']:
        row=source[q];predicted=scoring.decode(reference[q]['stream']['text']);assert isinstance(predicted,dict)
        requested=set(predicted)|set(row['arguments'])
        records['NATIVE'] += [(row,k,-1,'unlabelled') for k in row['tool']['parameters'] if k in requested]
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,checkpoint);del checkpoint
    model.requires_grad_(False);model.eval();object.__setattr__(model,'_copy_enabled',False)
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),manifest=manifest,device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_base_parameters=0,
        sources={k:sha(getattr(args,k)) for k in ('schema_data','composition_data','binding_data','native_data','panel','reference')},
        input_contract='feature_raw removes gold values/keys/labels; target field and full schema/request only; targets attached after extraction'))
    features={s:extract(model,tok,rows) for s,rows in records.items()};torch.save(features,out/'FEATURES.pt')
    write(out/'FEATURES.json',dict(sha256=sha(out/'FEATURES.pt'),counts={s:len(v['metadata']) for s,v in features.items()},
          timing={s:v['timing'] for s,v in features.items()},peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    # Small heads train on CPU. Keep model allocated until worker exits; no second GPU.
    torch.set_num_threads(1)
    heads=[fit(features,kind,seed,out) for kind in ('bag','contextual') for seed in (20261208,20261209,20261210)]
    write(out/'READOUT.json',dict(heads=heads,seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','schema-data','composition-data','binding-data','native-data','panel','reference','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
