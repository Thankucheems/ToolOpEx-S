"""Bare 3B versus inherited LoRA, raw versus model-native chat input."""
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
from .native_field_plan import inference_raw
from .field_local_probe import assemble
from .train_controlled import sha
from .io_utils import write

CHAT_DATE='07 Dec 2026'


@torch.no_grad()
def set_lora(saved,enabled):
    for module,weight in saved:
        if enabled:module.b.copy_(weight)
        else:module.b.zero_()


def extracted_assembly(outputs):
    combined={};errors={}
    for field,text in outputs.items():
        value,full,error=scoring.parse(text)
        if value is None or set(value)!={field}:errors[field]=error or 'Expected exactly the target key'
        else:combined[field]=value[field]
    return (None,errors) if errors else (combined,{})


def read(p):return list(map(json.loads,Path(p).read_text().splitlines()))


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();rows=read(args.data)
    if args.kind=='native':
        panel=json.loads(Path(args.panel).read_text());assert sha(args.data)==panel['data_sha256'];by_q={r['query_id']:r for r in rows};rows=[by_q[q] for q in panel['query_ids']]
        reference={r['query_id']:r for r in read(args.reference) if r['mode']=='shared_lm'}
    else:
        path=Path(args.data);manifest=json.loads((path.parent/'MANIFEST.json').read_text());assert sha(path)==manifest['sha256'][path.name]
    assert len(rows)=={'native':64,'fresh':192,'schema':84,'composition':144,'binding':144}[args.kind]
    if args.replay_format=='fields':cached={(r['query_id'],r['field']):r['stream']['text'] for r in read(args.replay_file) if r['mode']=='no_prefix'}
    else:
        target={r['query_id']:r['target_field'] for r in rows}
        cached={(r['query_id'],target[r['query_id']]):r['stream']['text'] for r in read(args.replay_file) if r['mode']=='no_prefix'}
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda').eval()
    first=inference_raw(rows[0],tok,next(iter(rows[0]['tool']['parameters'])))
    ids=torch.tensor([tok(first['prompt'],add_special_tokens=False)['input_ids']],device='cuda')
    original=model(input_ids=ids,use_cache=False).logits[0,-1].float().cpu()
    stops=model.generation_config.eos_token_id;stops=[stops] if isinstance(stops,int) else list(stops)
    model=engine.install(model);checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,checkpoint);del checkpoint
    model.requires_grad_(False);model.eval();object.__setattr__(model,'_copy_enabled',False)
    saved=[(getattr(layer.self_attn,name),getattr(layer.self_attn,name).b.detach().clone()) for layer in model.model.layers for name in ('q_proj','v_proj')]
    assert any(weight.abs().max()>0 for _,weight in saved)
    set_lora(saved,False);actual=model(input_ids=ids,use_cache=False).logits[0,-1].float().cpu()
    assert torch.equal(original,actual),'LoRA-off must preserve bare model next-token logits exactly'
    assert all(not module.b.any() for module,_ in saved)
    chat=tok.apply_chat_template([dict(role='user',content=first['prompt'])],tokenize=False,add_generation_prompt=True,date_string=CHAT_DATE)
    write(out/'BARE_MODEL_CHECK.json',dict(exact_logits=True,max_abs=float((original-actual).abs().max()),lora_modules=len(saved),
        prompt_sha256=hashlib.sha256(first['prompt'].encode()).hexdigest(),chat_prompt=chat,chat_date=CHAT_DATE))
    set_lora(saved,True)
    write(out/'LOADED.json',dict(base_checkpoint_sha256=sha(args.checkpoint),data_sha256=sha(args.data),replay_sha256=sha(args.replay_file),
        model_path=args.model,config_sha256=sha(Path(args.model)/'config.json'),tokenizer_config_sha256=sha(Path(args.model)/'tokenizer_config.json'),
        kind=args.kind,device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0,stop_token_ids=stops,
        legacy_stop_token_id=tok.eos_token_id,chat_date=CHAT_DATE,greedy=True,no_prefix=True,copy_enabled=False))
    modes=('bare_raw','bare_chat','lora_chat');totals=defaultdict(Counter);replays=[];max_tokens=512 if args.kind=='native' else 128
    with (out/'FIELDS.jsonl').open('x',encoding='utf-8') as ff,(out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as pf:
        for row in rows:
            q=row['query_id'];params=row['tool']['parameters'];gold=row['arguments']
            if args.kind=='native':
                predicted=scoring.decode(reference[q]['stream']['text']);assert isinstance(predicted,dict)
                plans={'predicted':list(predicted),'oracle':list(gold)}
            else:plans={'target':list(gold)}
            requested={k for ks in plans.values() for k in ks};assert requested<=params.keys();streams={m:{} for m in modes}
            for field in params:
                if field not in requested:continue
                raw=inference_raw(row,tok,field)
                if len(replays)<8:
                    set_lora(saved,True);item=items.tokenize_item(raw,tok)
                    stream=engine.generate(model,tok,item,engine.Intervention('shared',prefix='none'),max_tokens=max_tokens)
                    assert stream['text']==cached[q,field];replays.append(dict(query_id=q,field=field,exact_text=True))
                for mode in modes:
                    set_lora(saved,mode.startswith('lora'))
                    prompt=tok.apply_chat_template([dict(role='user',content=raw['prompt'])],tokenize=False,add_generation_prompt=True,date_string=CHAT_DATE) if mode.endswith('chat') else raw['prompt']
                    item=items.tokenize_item(dict(raw,prompt=prompt),tok);assert item['answer']=='{}' and not item['labels']
                    tick=time.monotonic();stream=engine.generate(model,tok,item,engine.Intervention('shared',prefix='none'),max_tokens=max_tokens,stop_token_ids=stops)
                    streams[mode][field]=stream;value,error=assemble({field:stream['text']});parsed,parse_error=extracted_assembly({field:stream['text']})
                    score=scoring.evaluate(stream['text'],{field:gold[field]} if field in gold else {},{field:params[field]})
                    ff.write(json.dumps(dict(query_id=q,field=field,mode=mode,stream=stream,result=score,strict_structure=value is not None,
                        extraction_structure=parsed is not None,assembly_errors=error,extraction_errors=parse_error,
                        requested_by=[p for p,ks in plans.items() if field in ks],seconds=time.monotonic()-tick),ensure_ascii=False)+'\n');ff.flush()
            for plan,keys in plans.items():
                for mode in modes:
                    outputs={k:streams[mode][k]['text'] for k in keys};value,error=assemble(outputs);parsed,parse_error=extracted_assembly(outputs)
                    text=json.dumps(value,ensure_ascii=False) if value is not None else '<field_assembly_failed>'
                    parsed_text=json.dumps(parsed,ensure_ascii=False) if parsed is not None else '<field_extraction_failed>'
                    score=scoring.evaluate(text,gold,params);sensitivity=scoring.evaluate(parsed_text,gold,params)
                    caps=sum(not streams[mode][k]['terminated'] for k in keys);input_tokens=sum(streams[mode][k]['input_tokens'] for k in keys)
                    pf.write(json.dumps(dict(query_id=q,plan=plan,mode=mode,plan_keys=keys,field_outputs=outputs,text=text,result=score,
                        extraction_result=sensitivity,extraction_text=parsed_text,assembly_errors=error,extraction_errors=parse_error,caps=caps,input_tokens=input_tokens),ensure_ascii=False)+'\n');pf.flush()
                    totals[plan+'/'+mode].update(n=1,correct=score['raw_typed_exact'],extraction_correct=sensitivity['raw_typed_exact'],valid=score['valid'],caps=caps,input_tokens=input_tokens)
    assert len(replays)==8;write(out/'REPLAY_CHECK.json',replays)
    write(out/'READOUT.json',dict(counts=dict(totals),seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','kind','replay-file','replay-format','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--panel');p.add_argument('--reference');run(p.parse_args())
