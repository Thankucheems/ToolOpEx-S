"""Evaluate an already selected fixed adapter; no model or checkpoint selection."""
import argparse
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from . import engine
from .io_utils import write
from .train_controlled import build,evaluate,sha
from .eval_composition import evaluate_records
from .field_local_probe import evaluate_records as evaluate_local


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    source=Path(args.data);manifest=json.loads((source/'MANIFEST.json').read_text())
    assert all(sha(source/k)==v for k,v in manifest['sha256'].items())
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    engine.configure_experts(model,delta.get('expert_form','dense'))
    model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    group=delta.get('grouping','semantic');assert delta['input'] in ('schema','evidence')
    object.__setattr__(model,'_expert_input',delta['input'])
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    model.requires_grad_(False);model.eval()
    write(out/'LOADED.json',dict(experts_sha256=sha(args.experts),base_sha256=sha(args.checkpoint),manifest=manifest,
          delta_metadata={k:v for k,v in delta.items() if k!='experts'},device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0))
    rows=[json.loads(x) for x in (source/'DEV.jsonl').read_text().splitlines()]
    single_modes=tuple(args.single_modes.split(','))
    assert set(single_modes)<=set(('planned','shared','swapped','no_prefix')) and len(set(single_modes))==len(single_modes)
    final=evaluate(model,tok,[build(r,tok,group) for r in rows],out/'FINAL_DEV.jsonl',single_modes)
    if args.composition_data:
        path=Path(args.composition_data);m=json.loads((path.parent/'MANIFEST.json').read_text())
        assert sha(path)==m['sha256'][path.name]
        evaluate_records(model,tok,[json.loads(x) for x in path.read_text().splitlines()],group,out/'composition')
    for kind in ('composition','binding'):
        path=getattr(args,'local_'+kind+'_data',None)
        if not path:continue
        path=Path(path);m=json.loads((path.parent/'MANIFEST.json').read_text())
        assert sha(path)==m['sha256'][path.name]
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        assert all(r['split']=='DEV_'+kind.upper() for r in rows)
        evaluate_local(model,tok,rows,group,out/('local_'+kind),args.local_modes)
        if group=='semantic':evaluate_local(model,tok,rows,'type',out/('type_route_'+kind))
    write(out/'READOUT.json',dict(final=final,seconds=time.monotonic()-started,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','data','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--composition-data')
    p.add_argument('--local-composition-data')
    p.add_argument('--local-binding-data')
    p.add_argument('--single-modes',default='planned,shared,swapped,no_prefix')
    p.add_argument('--local-modes',default='target_planned,target_shared,no_prefix')
    run(p.parse_args())
