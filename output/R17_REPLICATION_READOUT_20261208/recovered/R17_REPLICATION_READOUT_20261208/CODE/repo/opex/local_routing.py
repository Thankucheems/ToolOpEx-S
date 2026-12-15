"""Input-predicted routing for one-target-prefix generation; strict assembly."""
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
from .train_controlled import sha
from .router_probe import extract,classification
from .field_local_probe import assemble,target_prompt


def type_bank(spec):
    # Deliberately limited baseline, never inferred from the answer type.
    return {'number':1,'string':2}[spec['type']]


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    source=Path(args.data);manifest=json.loads((source.parent/'MANIFEST.json').read_text())
    assert sha(source)==manifest['sha256'][source.name]
    records=[json.loads(x) for x in source.read_text().splitlines()]
    assert len(records)==144 and all(r['split'] in ('DEV_COMPOSITION','DEV_BINDING') for r in records)
    byid={r['query_id']:r for r in records}
    oracle_reference={r['query_id']:r for r in map(json.loads,Path(args.reference).read_text().splitlines()) if r['mode']=='target_planned'}
    routing_reference={(r['query_id'],r['route']):r for r in map(json.loads,Path(args.routing_reference).read_text().splitlines()) if r['query_id'] in byid}
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['expert_form']=='constant' and delta['grouping']=='semantic' and delta['input']=='evidence'
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False);model.requires_grad_(False);model.eval()
    hashes={kind:sha(Path(args.routers)/('ROUTER_'+kind+'.pt')) for kind in ('bag','contextual')}
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),routers_sha256=hashes,
          data_sha256=sha(source),oracle_reference_sha256=sha(args.reference),routing_reference_sha256=sha(args.routing_reference),
          device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0))
    features=extract(model,tok,records);indices={(m['query_id'],m['field']):i for i,m in enumerate(features['metadata'])}
    predicted={'oracle':features['targets']}
    for kind in ('bag','contextual'):
        state=torch.load(Path(args.routers)/('ROUTER_'+kind+'.pt'),map_location='cpu',weights_only=True)
        head=torch.nn.Linear(model.config.hidden_size,3);head.load_state_dict(state['head'],strict=True);head.requires_grad_(False);head.eval()
        predicted[kind]=head(features[kind]).argmax(-1)
    predicted['type_rule']=torch.tensor([type_bank(byid[m['query_id']]['tool']['parameters'][m['field']]) for m in features['metadata']])
    scores={route:classification(pred,features['targets']) for route,pred in predicted.items()}
    write(out/'ROUTING.json',dict(classification=scores,feature_seconds=features['extraction_seconds']))
    totals=defaultdict(Counter);replays=0
    with (out/'FIELDS.jsonl').open('x',encoding='utf-8') as f, (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as assembled:
        for row in records:
            q=row['query_id'];raw=items.build_item(row,tok);fields=raw['schema_fields']
            plans={route:[int(pred[indices[q,field]]) for field in fields] for route,pred in predicted.items()}
            for kind in ('bag','contextual'):assert plans[kind]==routing_reference[q,kind]['assignments']
            collected={route:{} for route in predicted};metadata={route:Counter() for route in predicted}
            for index,field in enumerate(fields):
                item=items.tokenize_item(dict(raw,prompt=target_prompt(raw['prompt'],field)),tok);oracle_text=None
                for route,assignments in plans.items():
                    item['expert_assignments']=assignments
                    tick=time.monotonic();stream=engine.generate(model,tok,item,engine.Intervention('planned',prefix_fields=(index,)),max_tokens=128)
                    seconds=time.monotonic()-tick
                    if route=='oracle':
                        oracle_text=stream['text'];assert oracle_text==oracle_reference[q]['field_outputs'][field];replays+=1
                    elif assignments[index]==plans['oracle'][index]:assert stream['text']==oracle_text
                    collected[route][field]=stream['text']
                    value,errors=assemble({field:stream['text']})
                    result=scoring.evaluate(stream['text'],{field:row['arguments'][field]},{field:row['tool']['parameters'][field]})
                    metadata[route].update(field_correct=result['raw_typed_exact'] and value is not None,field_structural=value is not None,
                          output_tokens=stream['output_tokens'],input_tokens=stream['input_tokens'],generation_caps=not stream['terminated'])
                    f.write(json.dumps(dict(query_id=q,field=field,route=route,bank=assignments[index],stream=stream,result=result,
                          structural_error=errors,seconds=seconds),ensure_ascii=False)+'\n');f.flush()
            for route,outputs in collected.items():
                obj,errors=assemble(outputs);text=json.dumps(obj,ensure_ascii=False) if obj is not None else '<field_assembly_failed>'
                result=scoring.evaluate(text,row['arguments'],row['tool']['parameters'])
                assembled.write(json.dumps(dict(query_id=q,route=route,assignments=plans[route],field_outputs=outputs,text=text,
                      result=result,assembly_errors=errors,field_counts=dict(metadata[route])),ensure_ascii=False)+'\n');assembled.flush()
                totals[route].update(n=1,correct=result['raw_typed_exact'],valid=result['valid'],**metadata[route])
    write(out/'READOUT.json',dict(counts=dict(totals),oracle_field_text_replays=replays,classification=scores,
          seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','routers','data','reference','routing-reference','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
