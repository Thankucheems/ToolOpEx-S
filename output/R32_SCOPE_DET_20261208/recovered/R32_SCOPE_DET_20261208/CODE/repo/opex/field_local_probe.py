"""Frozen field-targeted generation with all versus only target field prefixes."""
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
from .train_controlled import sha,assignments


def target_prompt(prompt,field):
    assert prompt.endswith('JSON:')
    return prompt[:-len('JSON:')]+'For this step, output a JSON object with only the parameter '+json.dumps(field)+'.\nJSON:'


def assemble(outputs):
    """No answers, repair, filtering, expression evaluation or missing-key filling."""
    combined={};errors={}
    for field,text in outputs.items():
        try:
            value=scoring.decode(text.strip())
            if set(value)!={field}:raise ValueError('Expected exactly the requested key')
            combined[field]=value[field]
        except (ValueError,TypeError) as exc:errors[field]=str(exc)
    return (None,errors) if errors else (combined,{})


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    source=Path(args.data);manifest=json.loads((source.parent/'MANIFEST.json').read_text())
    assert sha(source)==manifest['sha256'][source.name]
    records=[json.loads(x) for x in source.read_text().splitlines()]
    assert all(r['split'] in ('DEV_COMPOSITION','DEV_BINDING') for r in records)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['input']=='evidence'
    grouping=delta.get('grouping','semantic')
    assert grouping in ('semantic','shared','shuffled','type')
    engine.configure_experts(model,delta.get('expert_form','dense'))
    model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    model.requires_grad_(False);model.eval()
    object.__setattr__(model,'_expert_input','evidence')
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),data_sha256=sha(source),
          device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0,grouping=grouping,expert_form=delta.get('expert_form','dense'),
          field_plan='All schema fields are explicitly requested by construction; oracle operation classes, no value-based decisions'))
    evaluate_records(model,tok,records,grouping,out,args.modes)


@torch.inference_mode()
def evaluate_records(model,tok,records,grouping,out,modes='target_planned'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    modes=tuple(modes.split(','))
    assert len(set(modes))==len(modes) and set(modes)<=set(('all_planned','target_planned','all_shared','target_shared','no_prefix','other_experts_off'))
    totals=defaultdict(Counter)
    with (out/'FIELDS.jsonl').open('x',encoding='utf-8') as f, (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as assembled:
        for row in records:
            raw=items.build_item(row,tok)
            collected={mode:{} for mode in modes}
            metadata={mode:Counter() for mode in modes}
            for field_index,field in enumerate(raw['schema_fields']):
                targeted=dict(raw,prompt=target_prompt(raw['prompt'],field))
                item=items.tokenize_item(targeted,tok)
                item['expert_assignments']=assignments(row,item['schema_fields'],grouping)
                for mode in modes:
                    if mode=='other_experts_off':
                        iv=engine.Intervention('planned',field_overrides=tuple((i,-1) for i in range(len(item['schema_fields'])) if i!=field_index))
                    else:
                        iv=engine.Intervention(prefix='none') if mode=='no_prefix' else engine.Intervention(
                            'planned' if mode.endswith('planned') else 'shared',
                            prefix_fields=(field_index,) if mode.startswith('target_') else None)
                    tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=128);seconds=time.monotonic()-tick
                    collected[mode][field]=stream['text']
                    score=scoring.evaluate(stream['text'],{field:row['arguments'][field]},{field:row['tool']['parameters'][field]})
                    value,error=assemble({field:stream['text']})
                    metadata[mode].update(field_correct=score['raw_typed_exact'] and value is not None,
                                          field_structural=value is not None,output_tokens=stream['output_tokens'],input_tokens=stream['input_tokens'])
                    f.write(json.dumps(dict(query_id=row['query_id'],field=field,mode=mode,stream=stream,result=score,
                          structural_error=error,seconds=seconds),ensure_ascii=False)+'\n');f.flush()
            for mode,outputs in collected.items():
                result,errors=assemble(outputs)
                text=json.dumps(result,ensure_ascii=False) if result is not None else '<field_assembly_failed>'
                score=scoring.evaluate(text,row['arguments'],row['tool']['parameters'])
                assembled.write(json.dumps(dict(query_id=row['query_id'],mode=mode,field_outputs=outputs,
                      assembly_errors=errors,text=text,result=score,field_counts=dict(metadata[mode])),ensure_ascii=False)+'\n');assembled.flush()
                totals[mode].update(n=1,correct=score['raw_typed_exact'],valid=score['valid'],**metadata[mode])
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--modes',default='all_planned,target_planned,all_shared,target_shared,no_prefix')
    run(p.parse_args())
