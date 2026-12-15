"""Repeat identical zero-adapter gradients with default and math SDPA backends."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
from transformers import AutoModelForCausalLM,AutoTokenizer
from . import engine
from .train_scope import build
from .train_controlled import intervention,sha
from .io_utils import write


def run(args):
    if args.deterministic:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    model.requires_grad_(False);engine.configure_experts(model,'constant');model.pyramid.experts[0].requires_grad_(True)
    gain=json.loads(Path(args.gains).read_text())['gains'][0];model.pyramid.experts[0].gain.fill_(gain)
    object.__setattr__(model,'_expert_input','evidence');object.__setattr__(model,'_normalize_expert_input',True);object.__setattr__(model,'_copy_enabled',False)
    rows=list(map(json.loads,Path(args.data).read_text().splitlines()));order=json.loads(Path(args.order).read_text())['indices'][0]
    batch=[build(rows[i],tok,'shared') for i in order];model.train()
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),data_sha256=sha(args.data),gain=gain,query_ids=[i['query_id'] for i in batch],
        device=os.environ.get('CUDA_VISIBLE_DEVICES'),attn_implementation=model.config._attn_implementation,attention_dropout=model.config.attention_dropout,
        torch=torch.__version__,cuda=torch.version.cuda,flash_enabled=torch.backends.cuda.flash_sdp_enabled(),mem_efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
        math_enabled=torch.backends.cuda.math_sdp_enabled(),deterministic_algorithms=torch.are_deterministic_algorithms_enabled()))
    all_results={};vectors={}
    for backend in ('default','math'):
        results=[];grads=[]
        for rep in range(4):
            torch.manual_seed(20261208);model.zero_grad(set_to_none=True);losses=[]
            context=sdpa_kernel(SDPBackend.MATH) if backend=='math' else nullcontext()
            with context:
                for item in batch:
                    logits,_=engine.teacher(model,item,intervention(item));truth=torch.tensor(item['answer_ids'],device=logits.device)
                    loss=F.cross_entropy(logits,truth);(loss/len(batch)).backward();losses.append(float(loss.detach()))
            weight=model.pyramid.experts[0].weight;grad=weight.grad.detach().float().cpu().clone();grads.append(grad)
            ref=grads[0];den=ref.norm().clamp_min(1e-12)
            results.append(dict(repeat=rep,losses=losses,mean_loss=sum(losses)/len(losses),gpu_grad_norm=float(weight.grad.norm()),
                max_abs_vs_first=float((grad-ref).abs().max()),relative_l2_vs_first=float((grad-ref).norm()/den),
                cosine_vs_first=float(F.cosine_similarity(grad,ref,dim=0)),sign_changes_vs_first=int((grad.sign()!=ref.sign()).sum()),
                exact_gradient=torch.equal(grad,ref)))
            assert not weight.detach().any(),'Diagnostic must never update the adapter'
        all_results[backend]=results;vectors[backend]=[v.tolist() for v in grads]
    write(out/'GRADIENTS.json',vectors)
    write(out/'READOUT.json',dict(results=all_results,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','data','order','gains','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--deterministic',action='store_true');run(p.parse_args())
