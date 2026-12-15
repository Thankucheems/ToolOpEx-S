"""Native value generation under frozen predicted versus explicitly oracle key plans."""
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
from .field_local_probe import target_prompt,assemble
from .train_controlled import sha
from .io_utils import write


def inference_raw(row,tok,field):
    raw=items.build_item(dict(row,arguments={}),tok)
    raw.update(prompt=target_prompt(raw['prompt'],field),answer='{}',fields=[],labels={})
    return raw


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    panel=json.loads(Path(args.panel).read_text());assert sha(args.data)==panel['data_sha256']
    source={r['query_id']:r for r in map(json.loads,Path(args.data).read_text().splitlines())}
    records=[source[q] for q in panel['query_ids']];assert len(records)==64
    reference={r['query_id']:r for r in map(json.loads,Path(args.reference).read_text().splitlines()) if r['mode']=='shared_lm'}
    assert reference.keys()=={r['query_id'] for r in records}
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['expert_form']=='constant' and delta['grouping']=='shared'
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False);model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),data_sha256=sha(args.data),
          panel_sha256=sha(args.panel),reference_sha256=sha(args.reference),device=os.environ.get('CUDA_VISIBLE_DEVICES'),
          trainable_parameters=0,oracle='Gold keys only in oracle plan; no gold values/labels in tokenized input'))
    totals=defaultdict(Counter);plan_counts=Counter()
    with (out/'FIELDS.jsonl').open('x',encoding='utf-8') as fields_out,(out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as pred_out:
        for row in records:
            q=row['query_id'];params=row['tool']['parameters'];gold=row['arguments']
            predicted=scoring.decode(reference[q]['stream']['text']);assert isinstance(predicted,dict)
            plans={'predicted':list(predicted),'oracle':list(gold)}
            plan_counts.update(n=1,correct_predicted_keys=set(predicted)==set(gold),missing=len(set(gold)-set(predicted)),extra=len(set(predicted)-set(gold)))
            requested=set(predicted)|set(gold);unknown=requested-set(params)
            outputs={m:{} for m in ('no_prefix','shared','adapted')};streams={m:{} for m in outputs}
            for field_index,field in enumerate(params):
                if field not in requested:continue
                item=items.tokenize_item(inference_raw(row,tok,field),tok)
                assert item['answer']=='{}' and item['labels']=={} and item['fields']==[]
                item['expert_assignments']=[0]*len(item['schema_fields'])
                for mode in outputs:
                    iv=engine.Intervention('shared',prefix='none') if mode=='no_prefix' else engine.Intervention(
                        'planned' if mode=='adapted' else 'shared',prefix_fields=(field_index,))
                    tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=512)
                    outputs[mode][field]=stream['text'];streams[mode][field]=stream
                    score=scoring.evaluate(stream['text'],{field:gold[field]} if field in gold else {},{field:params[field]})
                    fields_out.write(json.dumps(dict(query_id=q,field=field,mode=mode,stream=stream,result=score,
                          requested_by=[p for p,ks in plans.items() if field in ks],seconds=time.monotonic()-tick),ensure_ascii=False)+'\n');fields_out.flush()
            for plan,keys in plans.items():
                for mode in outputs:
                    selected={k:outputs[mode][k] for k in keys if k not in unknown}
                    value,errors=assemble(selected)
                    if any(k in unknown for k in keys):value=None;errors['__plan__']='Requested key outside schema'
                    text=json.dumps(value,ensure_ascii=False) if value is not None else '<field_assembly_failed>'
                    score=scoring.evaluate(text,gold,params)
                    caps=sum(not streams[mode][k]['terminated'] for k in selected)
                    pred_out.write(json.dumps(dict(query_id=q,plan=plan,mode=mode,plan_keys=keys,field_outputs=selected,
                         assembly_errors=errors,text=text,result=score,caps=caps),ensure_ascii=False)+'\n');pred_out.flush()
                    totals[plan+'/'+mode].update(n=1,raw=score['raw_typed_exact'],semantic=score['raw_semantic'],p1_semantic=score['p1_semantic'],
                         valid=score['valid'],correct_fields=len(score['correct_fields']),caps=caps,generated_fields=len(selected))
    write(out/'READOUT.json',dict(counts=dict(totals),plan_counts=dict(plan_counts),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','panel','reference','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
