"""Predeclared hard-prompt controls for learned constant input-prefix adapters."""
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
from .native_field_plan import inference_raw
from .field_local_probe import assemble
from .train_controlled import sha
from .io_utils import write

COMMON='Follow the request for this parameter and make only the changes it asks for. Return only the requested one-key JSON object.'
NUMERIC='If this parameter requires arithmetic, finish the calculation before writing its value. Write a JSON numeric literal, never an unevaluated expression. If no calculation is requested for this parameter, retain the supplied number.'
TEXT='Apply only the text transformation requested for this parameter. For lowercase conversion, change uppercase letters to lowercase while preserving every other character, including spaces, digits, and punctuation. For date conversion, use the requested date format. Otherwise retain the supplied text exactly.'
GENERIC=COMMON+' If a calculation or conversion is requested for this parameter, complete it before writing the value; otherwise preserve the supplied value. Numbers must be JSON numeric literals, never unevaluated expressions. For text transformations, preserve every character except those explicitly requested to change.'


def prompt_instruction(prompt,spec,style):
    assert prompt.endswith('JSON:') and style in ('generic','typed')
    if style=='generic':hint=GENERIC
    else:
        kind=spec['type'].split(',')[0].strip()
        extra=NUMERIC if kind in ('int','integer','float','number') else TEXT if kind in ('str','string') else ''
        hint=COMMON+(' '+extra if extra else '')
    return prompt[:-len('JSON:')]+hint+'\nJSON:'


def read(p):return list(map(json.loads,Path(p).read_text().splitlines()))


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();rows=read(args.data)
    if args.kind=='native':
        panel=json.loads(Path(args.panel).read_text());assert sha(args.data)==panel['data_sha256'];by_q={r['query_id']:r for r in rows};rows=[by_q[q] for q in panel['query_ids']]
        reference={r['query_id']:r for r in read(args.reference) if r['mode']=='shared_lm'}
    else:
        source=Path(args.data);manifest=json.loads((source.parent/'MANIFEST.json').read_text())
        assert sha(source)==manifest['sha256'][source.name]
    assert len(rows)=={'native':64,'fresh':192,'schema':84,'composition':144,'binding':144}[args.kind]
    if args.replay_format=='fields':cached={(r['query_id'],r['field']):r['stream']['text'] for r in read(args.replay_file) if r['mode']==args.replay_mode}
    else:
        targets={r['query_id']:r['target_field'] for r in rows}
        cached={(r['query_id'],targets[r['query_id']]):r['stream']['text'] for r in read(args.replay_file) if r['mode']==args.replay_mode}
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    model.requires_grad_(False);model.eval();object.__setattr__(model,'_copy_enabled',False)
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),data_sha256=sha(args.data),replay_sha256=sha(args.replay_file),kind=args.kind,
        device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0,instructions=dict(common=COMMON,numeric=NUMERIC,text=TEXT,generic=GENERIC),
        input_contract='Original schema/request/target only; no gold values or operation labels; fixed textual hints selected by target schema type'))
    modes=('generic_shared','generic_none','typed_shared','typed_none');totals=defaultdict(Counter);replays=[]
    max_tokens=512 if args.kind=='native' else 128
    with (out/'FIELDS.jsonl').open('x',encoding='utf-8') as ff,(out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as pf:
        for row in rows:
            q=row['query_id'];params=row['tool']['parameters'];gold=row['arguments']
            if args.kind=='native':
                predicted=scoring.decode(reference[q]['stream']['text']);assert isinstance(predicted,dict)
                plans={'predicted':list(predicted),'oracle':list(gold)}
            else:plans={'target':list(gold)}
            requested={k for keys in plans.values() for k in keys};assert requested<=params.keys()
            streams={m:{} for m in modes}
            for field in params:
                if field not in requested:continue
                raw=inference_raw(row,tok,field);index=raw['schema_fields'].index(field)
                if len(replays)<8:
                    item=items.tokenize_item(raw,tok);stream=engine.generate(model,tok,item,engine.Intervention('shared',prefix_fields=(index,)),max_tokens=max_tokens)
                    assert stream['text']==cached[q,field];replays.append(dict(query_id=q,field=field,exact_text=True))
                for mode in modes:
                    style,prefix=mode.split('_');modified=dict(raw,prompt=prompt_instruction(raw['prompt'],params[field],style))
                    item=items.tokenize_item(modified,tok);assert item['answer']=='{}' and not item['labels']
                    iv=engine.Intervention('shared',prefix='none') if prefix=='none' else engine.Intervention('shared',prefix_fields=(index,))
                    tick=time.monotonic();stream=engine.generate(model,tok,item,iv,max_tokens=max_tokens);streams[mode][field]=stream
                    value,error=assemble({field:stream['text']});score=scoring.evaluate(stream['text'],{field:gold[field]} if field in gold else {},{field:params[field]})
                    ff.write(json.dumps(dict(query_id=q,field=field,mode=mode,stream=stream,result=score,structural=value is not None,
                        requested_by=[p for p,keys in plans.items() if field in keys],assembly_errors=error,seconds=time.monotonic()-tick),ensure_ascii=False)+'\n');ff.flush()
            for plan,keys in plans.items():
                for mode in modes:
                    outputs={k:streams[mode][k]['text'] for k in keys};value,error=assemble(outputs)
                    text=json.dumps(value,ensure_ascii=False) if value is not None else '<field_assembly_failed>'
                    score=scoring.evaluate(text,gold,params);caps=sum(not streams[mode][k]['terminated'] for k in keys)
                    input_tokens=sum(streams[mode][k]['input_tokens'] for k in keys);output_tokens=sum(streams[mode][k]['output_tokens'] for k in keys)
                    pf.write(json.dumps(dict(query_id=q,plan=plan,mode=mode,plan_keys=keys,field_outputs=outputs,text=text,result=score,
                        assembly_errors=error,caps=caps,input_tokens=input_tokens,output_tokens=output_tokens),ensure_ascii=False)+'\n');pf.flush()
                    totals[plan+'/'+mode].update(n=1,correct=score['raw_typed_exact'],valid=score['valid'],caps=caps,input_tokens=input_tokens,output_tokens=output_tokens)
    assert len(replays)==8;write(out/'REPLAY_CHECK.json',replays)
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','kind','replay-file','replay-format','replay-mode','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--panel');p.add_argument('--reference');run(p.parse_args())
