"""Frozen adapter and frozen demand-head readout on new paired target requests."""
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
from .demand_router import extract,compatible_bank
from .native_field_plan import inference_raw,native_plan_bank
from .router_probe import classification
from .field_local_probe import assemble
from .train_controlled import sha
from .io_utils import write


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();path=Path(args.data)
    manifest=json.loads((path.parent/'MANIFEST.json').read_text());assert manifest['version']=='fresh_demand_v1' and sha(path)==manifest['sha256'][path.name]
    frozen_path=path.parent/'FROZEN_MODELS.json';assert sha(frozen_path)==manifest['frozen_candidates_sha256']
    frozen=json.loads(frozen_path.read_text());rows=list(map(json.loads,path.read_text().splitlines()));assert len(rows)==192
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True);group=delta['grouping'];assert delta['expert_form']=='constant'
    matched=[m for m in frozen['models'] if m['sha256']==sha(args.experts)];assert len(matched)==1 and sha(args.checkpoint)==matched[0]['base_sha256']
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    model.requires_grad_(False);model.eval();object.__setattr__(model,'_expert_input','evidence')
    object.__setattr__(model,'_normalize_expert_input',True);object.__setattr__(model,'_copy_enabled',False)
    write(out/'LOADED.json',dict(experts_sha256=sha(args.experts),base_sha256=sha(args.checkpoint),data_sha256=sha(path),
        frozen_candidates_sha256=sha(frozen_path),group=group,seed=delta['seed'],device=os.environ.get('CUDA_VISIBLE_DEVICES'),anchor=args.anchor,trainable_parameters=0))
    policies={};heads=[]
    if args.anchor:
        features=extract(model,tok,[(r,r['target_field'],r['demand_class'],r['demand_subtype']) for r in rows])
        torch.save(features,out/'ROUTING_FEATURES.pt')
        write(out/'FEATURES.json',dict(sha256=sha(out/'ROUTING_FEATURES.pt'),timing=features['timing'],n=len(rows)))
        with (out/'ROUTING.jsonl').open('x',encoding='utf-8') as f:
            for spec in frozen['routers']:
                assert sha(spec['path'])==spec['sha256'];state=torch.load(spec['path'],map_location='cpu',weights_only=True)
                assert state['kind']=='contextual';head=torch.nn.Linear(features['contextual'].shape[1],3)
                head.load_state_dict(state['head']);head.eval();logits=head(features['contextual']);pred=logits.argmax(-1)
                name='contextual_'+str(spec['seed']);heads.append(name)
                for r,m,p,ls in zip(rows,features['metadata'],pred.tolist(),logits.tolist()):
                    assert r['query_id']==m['query_id'];bank=compatible_bank(p,r['tool']['parameters'][r['target_field']]);policies[name,r['query_id']]=bank
                    f.write(json.dumps(dict(head=name,query_id=r['query_id'],field=r['target_field'],target=r['demand_class'],prediction=p,bank=bank,logits=ls),ensure_ascii=False)+'\n')
                write(out/(name+'_CLASSIFICATION.json'),classification(pred,features['targets']))
    totals=defaultdict(Counter);live=[]
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for row in rows:
            field=row['target_field'];item=items.tokenize_item(inference_raw(row,tok,field),tok);index=item['schema_fields'].index(field)
            bank=native_plan_bank(row['tool']['parameters'][field],group,True);assert bank>=0
            item['expert_assignments']=[0]*len(item['schema_fields']);item['expert_assignments'][index]=bank
            streams={}
            for mode in (('adapted','shared','no_prefix') if args.anchor else ('adapted',)):
                iv=engine.Intervention('shared',prefix='none') if mode=='no_prefix' else engine.Intervention('planned' if mode=='adapted' else 'shared',prefix_fields=(index,))
                tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=128);streams[mode]=stream
                value,error=assemble({field:stream['text']});score=scoring.evaluate(stream['text'],row['arguments'],{field:row['tool']['parameters'][field]})
                f.write(json.dumps(dict(query_id=row['query_id'],field=field,mode=mode,bank=bank,stream=stream,result=score,
                    structural=value is not None,assembly_errors=error,seconds=time.monotonic()-tick),ensure_ascii=False)+'\n');f.flush()
                totals[mode].update(n=1,correct=score['raw_typed_exact'] and value is not None,structural=value is not None,caps=not stream['terminated'])
            if args.anchor and row['pair_id'].rsplit('_',1)[1] in ('0','6'):
                enabled=policies[heads[0],row['query_id']]>=0
                iv=engine.Intervention('planned',prefix_fields=(index,),scale=1.0 if enabled else 0.0)
                actual=engine.generate(model,tok,item,iv,max_tokens=128)
                assert actual['text']==streams['adapted' if enabled else 'shared']['text']
                live.append(dict(query_id=row['query_id'],head=heads[0],enabled=enabled,exact_text_replay=True))
    if args.anchor:assert len(live)==32;write(out/'LIVE_POLICY_CHECK.json',live)
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--anchor',action='store_true');run(p.parse_args())
