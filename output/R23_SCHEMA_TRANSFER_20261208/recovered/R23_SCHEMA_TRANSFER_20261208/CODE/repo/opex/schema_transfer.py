"""Strict target-only operations in previously unused real schema contexts."""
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
from .field_local_probe import assemble
from .native_field_plan import inference_raw
from .train_controlled import sha,SEMANTIC_GROUPS
from .io_utils import write


def native_type_bank(spec):
    kind=spec['type'].split(',')[0].strip()
    if kind in ('int','integer','float','number'):return 1
    if kind in ('str','string'):return 2
    raise ValueError('Unsupported target schema type: '+spec['type'])


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    path=Path(args.data);manifest=json.loads((path.parent/'MANIFEST.json').read_text());assert sha(path)==manifest['sha256'][path.name]
    rows=[json.loads(x) for x in path.read_text().splitlines()];assert len(rows)==84 and all(r['split']=='DEV_SCHEMA_TRANSFER' for r in rows)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True);group=delta['grouping']
    assert group in ('semantic','shared','type') and delta['expert_form']=='constant'
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False);model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),data_sha256=sha(path),
          grouping=group,interface=delta.get('interface','joint'),seed=delta['seed'],device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0,
          scope='Target field provided; no existence score; semantic planned uses oracle operation group; no gold values in model input'))
    modes=['planned']+(['type_route'] if group=='semantic' else [])+(['shared','no_prefix'] if args.controls else [])
    totals=defaultdict(Counter)
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for row in rows:
            field=row['target_field'];spec=row['tool']['parameters'][field];target_bank=native_type_bank(spec)
            item=items.tokenize_item(inference_raw(row,tok,field),tok);index=item['schema_fields'].index(field)
            assert item['answer']=='{}' and item['labels']=={}
            for mode in modes:
                bank=target_bank if mode=='type_route' or group=='type' else 0 if group=='shared' else SEMANTIC_GROUPS[row['operation']]
                item['expert_assignments']=[0]*len(item['schema_fields']);item['expert_assignments'][index]=bank
                iv=engine.Intervention('shared',prefix='none') if mode=='no_prefix' else engine.Intervention(
                    'shared' if mode=='shared' else 'planned',prefix_fields=(index,))
                tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=128)
                value,error=assemble({field:stream['text']});score=scoring.evaluate(stream['text'],row['arguments'],{field:spec})
                f.write(json.dumps(dict(query_id=row['query_id'],family_id=row['family_id'],group_id=row['group_id'],operation=row['operation'],
                    mode=mode,bank=bank,target_index=index,schema_fields=len(item['schema_fields']),stream=stream,result=score,
                    structural=value is not None,structural_error=error,seconds=time.monotonic()-tick),ensure_ascii=False)+'\n');f.flush()
                for key in (mode,mode+'/'+row['operation']):
                    totals[key].update(n=1,raw=score['raw_typed_exact'],semantic=score['raw_semantic'],structural=value is not None,
                                       valid=score['valid'],caps=not stream['terminated'])
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--controls',action='store_true')
    run(p.parse_args())
