"""Frozen two-path executions on TRAIN/CALIB for observable utility supervision."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from operation_pyramid import items
from . import engine,scoring
from .native_field_plan import inference_raw,native_plan_bank
from .field_local_probe import assemble
from .train_controlled import sha
from .io_utils import write


def strict_correct(text,field,truth):
    value,_=assemble({field:text})
    return value is not None and scoring.equal(value,{field:truth})


def pilot_rows(rows):
    selected={}
    for row in rows:selected.setdefault(row['demand_subtype'],row)
    return list(selected.values())


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();data=Path(args.data)
    manifest=json.loads((data/'MANIFEST.json').read_text());assert manifest['version']=='demand_scope_v2' and manifest['revision']==1
    source={}
    for split,n in [('TRAIN',2880),('CALIB',288)]:
        path=data/(split+'.jsonl');assert sha(path)==manifest['sha256'][path.name]
        rows=list(map(json.loads,path.read_text().splitlines()));assert len(rows)==n
        source[split]=pilot_rows(rows) if args.pilot else rows
    assert sha(args.checkpoint)==args.base_sha256 and sha(args.experts)==args.experts_sha256
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['expert_form']=='constant' and delta['grouping']=='semantic' and delta['interface']=='target_pair'
    engine.configure_experts(model,'constant');model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    model.requires_grad_(False);model.eval();object.__setattr__(model,'_copy_enabled',False)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True)
    replay={}
    if args.pilot_reference:
        replay={(r['split'],r['query_id']):r['stream']['text'] for r in map(json.loads,Path(args.pilot_reference).read_text().splitlines())}
        assert not args.pilot
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),seed=delta['seed'],mode=args.mode,
        manifest_sha256=sha(data/'MANIFEST.json'),data_sha256={s:sha(data/(s+'.jsonl')) for s in source},device=os.environ.get('CUDA_VISIBLE_DEVICES'),
        trainable_parameters=0,pilot=args.pilot,counts={s:len(rows) for s,rows in source.items()},max_tokens=128,stop_token_id=tok.eos_token_id))
    totals=defaultdict(Counter);checks=[];replayed=[]
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for split,rows in source.items():
            for row in rows:
                q=row['query_id'];field=row['target_field'];assert set(row['arguments'])=={field}
                raw=inference_raw(row,tok,field)
                # Changing gold fields/values/labels must not change any tokenized input.
                poisoned=dict(row,arguments={'__not_a_schema_key__':'GOLD_MUST_NOT_ENTER_739'},field_labels={'__fake__':'bad'})
                raw2=inference_raw(poisoned,tok,field)
                item=items.tokenize_item(raw,tok);other=items.tokenize_item(raw2,tok)
                for key in ('prompt_ids','spec_ids','request_ids'):
                    assert item[key]==other[key]
                assert item['answer']=='{}' and item['labels']=={} and item['fields']==[]
                index=item['schema_fields'].index(field);bank=native_plan_bank(row['tool']['parameters'][field],'semantic',True)
                assert bank in (1,2)
                item['expert_assignments']=[-1]*len(item['schema_fields']);item['expert_assignments'][index]=bank
                iv=engine.Intervention('planned' if args.mode=='adapted' else 'shared',prefix_fields=(index,))
                tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=128)
                correct=strict_correct(stream['text'],field,row['arguments'][field])
                if (split,q) in replay:
                    assert replay[split,q]==stream['text'];replayed.append(dict(split=split,query_id=q,exact_text=True))
                f.write(json.dumps(dict(split=split,query_id=q,field=field,mode=args.mode,bank=bank,stream=stream,
                    strict_correct=correct,demand_class=row['demand_class'],subtype=row['demand_subtype'],
                    prompt_sha256=hashlib.sha256(raw['prompt'].encode()).hexdigest(),seconds=time.monotonic()-tick),ensure_ascii=False)+'\n');f.flush()
                totals[split].update(n=1,correct=correct,caps=not stream['terminated'],input_tokens=stream['input_tokens'],output_tokens=stream['output_tokens'])
                totals[split+'/'+row['demand_subtype']].update(n=1,correct=correct)
                if args.pilot:checks.append(dict(split=split,query_id=q,field=field,bank=bank,target_index=index,gold_input_invariance=True))
    if replay:assert len(replayed)==len(replay)
    write(out/'INPUT_CHECK.json',dict(all_rows_gold_input_invariant=True,pilot_checks=checks))
    write(out/'PILOT_REPLAY.json',replayed)
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        predictions_sha256=sha(out/'PREDICTIONS.jsonl')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','base-sha256','experts','experts-sha256','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--mode',choices=['shared','adapted'],required=True);p.add_argument('--pilot',action='store_true');p.add_argument('--pilot-reference')
    run(p.parse_args())
