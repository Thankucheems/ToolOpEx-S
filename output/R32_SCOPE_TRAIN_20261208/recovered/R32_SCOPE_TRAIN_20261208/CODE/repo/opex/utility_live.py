"""Input-only utility decisions and real generation versus cached policy replay."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine
from .demand_router import feature_raw
from .native_field_plan import inference_raw,native_plan_bank
from .train_controlled import sha
from .io_utils import write


@torch.inference_mode()
def run(args):
    started=time.monotonic();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);data=Path(args.data)
    assert sha(data/'LIVE_REQUESTS.json')==args.requests_sha256
    source=json.loads((data/'LIVE_REQUESTS.json').read_text());tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    engine.configure_experts(model,'constant');model.requires_grad_(False);model.eval();object.__setattr__(model,'_copy_enabled',False)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True)
    heads={};configs={};experts={}
    for seed,spec in source['models'].items():
        assert sha(spec['path'])==spec['sha256'] and sha(args.checkpoint)==spec['base_sha256']
        experts[seed]=torch.load(spec['path'],map_location='cpu',weights_only=True)['experts']
    for h in source['heads']:
        p=data/'heads'/(h['name']+'.pt');assert sha(p)==h['checkpoint_sha256']
        config=torch.load(p,map_location='cpu',weights_only=True);head=torch.nn.Linear(model.config.hidden_size,3)
        head.load_state_dict(config['head']);head.eval();heads[h['name']]=head;configs[h['name']]=config
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),requests_sha256=sha(data/'LIVE_REQUESTS.json'),
        n_checks=len(source['checks']),device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0))
    feature_cache={};current=None;counts=Counter();max_error=0
    with (out/'CHECKS.jsonl').open('x',encoding='utf-8') as f:
        for check in source['checks']:
            row=check['row'];field=check['field'];assert row['arguments']=={}
            key=(check['split'],row['query_id'],field)
            if key not in feature_cache:
                raw=feature_raw(row,tok,field);ids=tok(raw['prompt'],add_special_tokens=False)['input_ids']
                hidden=model.model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False).last_hidden_state[0,-1].float().cpu()
                feature_cache[key]=hidden/hidden.square().mean().sqrt().clamp_min(1e-6)
            prob=heads[check['head']](feature_cache[key]).softmax(-1);utility=float(prob[2]-prob[0]);error=abs(utility-check['expected_utility'])
            max_error=max(max_error,error);assert error<1e-4
            bank=native_plan_bank(row['tool']['parameters'][field],'semantic',True)
            enabled=utility>configs[check['head']]['threshold'] and bank>=0;assert enabled==check['enabled']
            if current!=check['expert']:
                model.pyramid.experts.load_state_dict(experts[check['expert']],strict=True);current=check['expert']
            item=items.tokenize_item(inference_raw(row,tok,field),tok);index=item['schema_fields'].index(field)
            assert item['answer']=='{}' and not item['fields'] and not item['labels']
            item['expert_assignments']=[-1]*len(item['schema_fields']);item['expert_assignments'][index]=bank
            iv=engine.Intervention('planned' if enabled else 'shared',prefix_fields=(index,))
            stream=engine.generate(model,tok,item,iv,max_tokens=check['max_tokens']);assert stream['text']==check['expected_text']
            counts[check['split']]+=1;counts['enabled' if enabled else 'disabled']+=1
            f.write(json.dumps(dict(head=check['head'],split=check['split'],query_id=row['query_id'],field=field,enabled=enabled,
                utility=utility,utility_error=error,exact_text=True,stream=stream),ensure_ascii=False)+'\n');f.flush()
    write(out/'READOUT.json',dict(n=len(source['checks']),counts=dict(counts),unique_feature_forwards=len(feature_cache),max_utility_error=max_error,
        all_text_exact=True,seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','requests-sha256','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
