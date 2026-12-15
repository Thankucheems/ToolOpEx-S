"""Hardware interface probe on a fixed fixture, never a benchmark."""
import argparse
import os
from pathlib import Path
import sys
import time
from contextlib import nullcontext

import torch
from transformers import LlamaForCausalLM,AutoTokenizer
from .baseline import standard,answer_loss,reload_standard
from .encoding import Codec,DATE
from .generate import generate
from .io import save, fingerprint
from .routing import Positions,Routing,forward,seed_for,attach,auxiliary
from .schema import score
from .parity_controls import install_tiling

TOOL = {"name":"record_receipt","description":"Save receipt details.",
        "required":["code","net"],"parameters":{
        "code":{"type":"string","description":"Receipt identifier, preserve capitalization."},
        "net":{"type":"number","description":"Charge remaining after the refund."}}}
QUERY = 'On receipt A"b-17, I paid 120 then got 35 back. Record the code and remaining charge.'
GOLD = {"code":'A"b-17',"net":85}
NESTED_TOOL = {"name":"save_stops","description":"Record the stops exactly in order.",
    "required":["stops"],"parameters":{"stops":{"type":"array","items":{"type":"object",
    "required":["tag","open"],"properties":{
        "tag":{"type":"string","description":"Exact label."},
        "open":{"type":"boolean","description":"True if open."}}}}}}
NESTED_QUERY = 'Log two stops in order. North / A-17 is open, then Café "Sun" is closed.'
NESTED_GOLD = {"stops":[{"tag":"North / A-17","open":True},{"tag":'Café "Sun"',"open":False}]}


def differences(a,b):
    a,b = a.float(),b.float()
    return dict(max_abs=float((a-b).abs().max()),
                rel_rms=float((a-b).norm()/a.norm().clamp_min(1e-10)),
                same_argmax=bool((a.argmax(-1)==b.argmax(-1)).all()),
                candidates=[dict(ids=z.topk(3).indices.tolist(),values=z.topk(3).values.tolist())
                            for z in (a,b)] if a.ndim==1 else None)


@torch.no_grad()
def compare(model,blocks,prompt,ids,trace):
    full_ids = prompt.ids+ids[:-1]
    n = len(prompt.ids)
    c = Routing(Positions.build([prompt],[trace]))
    full = forward(model,blocks,c,input_ids=torch.tensor([full_ids],device=model.device),
                   use_cache=False).logits[0,n-1:]
    kv,cache = None,{}
    result = []
    for i,route in enumerate(trace):
        j = n+i
        cur = Routing(Positions.build([prompt],[[route]],i>0),cache,incremental=i>0)
        inp = full_ids[j-1:j] if i else prompt.ids
        x = forward(model,blocks,cur,input_ids=torch.tensor([inp],device=model.device),
                    past_key_values=kv,use_cache=True)
        kv = x.past_key_values
        rec = Routing(Positions.build([prompt],[trace[:i+1]]))
        y = forward(model,blocks,rec,input_ids=torch.tensor([full_ids[:j]],device=model.device),
                    use_cache=False)
        layers = {}
        if route[0] is not None:
            ix = len(rec.positions.sites)-1
            for l,r in cur.record.items():
                base = c.record[l]
                layers[l] = dict(
                    full=base["chosen"][ix].tolist(),kv=r["chosen"][0].tolist(),
                    recompute=rec.record[l]["chosen"][-1].tolist(),
                    gate_max=float((base["gates"][ix]-r["gates"][0]).abs().max()),
                    full_p=base["prob"][ix].tolist() if base["prob"] is not None else None,
                    kv_p=r["prob"][0].tolist() if r["prob"] is not None else None)
        result.append(dict(i=i,route=route,token=ids[i],cache=differences(full[i],x.logits[0,-1]),
                           recompute=differences(full[i],y.logits[0,-1]),layers=layers))
    return result


def main(args):
    out = Path(args.out)
    started = time.monotonic()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(args.seed)
    assert torch.cuda.device_count()==1
    codec = Codec(args.model)
    prompt = codec.prompt(TOOL,QUERY)
    ids = codec.answer(GOLD)
    trace = codec.trajectory(prompt,ids)
    hf = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    user = prompt.text.split("<|start_header_id|>user<|end_header_id|>\n\n")[1].split("<|eot_id|>")[0]
    expected = hf.apply_chat_template([dict(role="user",content=user)],tokenize=False,
                                      add_generation_prompt=True,date_string=DATE)
    assert prompt.text == expected and hf.encode(expected,add_special_tokens=False)==prompt.ids
    def fresh():
        dtype = torch.float32 if args.fp32 else torch.bfloat16
        return LlamaForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=dtype,
                                               attn_implementation="sdpa").to("cuda")
    raw = fresh()
    model = standard(raw,seed_for(args.seed,"qv")).eval()
    x = torch.tensor([prompt.ids+ids],device="cuda")
    labels = x.clone()
    labels[:,:len(prompt.ids)] = -100
    with torch.no_grad():
        original = model(input_ids=x,use_cache=False).logits
    blocks = [] if args.arm=="B0" else attach(model,args.arm,args.seed)
    if args.qualification and not args.fp32:
        install_tiling(model)
    model.eval()
    params = {n:p for n,p in model.named_parameters() if p.requires_grad}
    save(out/"LOADED.json",dict(arm=args.arm,device=os.environ["CUDA_VISIBLE_DEVICES"],
        uuid=str(torch.cuda.get_device_properties(0).uuid),trainable=sum(p.numel() for p in params.values()),
        bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        dtype=str(next(raw.parameters()).dtype),tiled=args.qualification and not args.fp32,
        names=list(params),deterministic=torch.are_deterministic_algorithms_enabled(),
        torch=torch.__version__,python=sys.version,template_equal=True,visible=torch.cuda.device_count(),
        peak_mib=torch.cuda.max_memory_reserved()/2**20))
    save(out/"FIXTURE.json",dict(tool=TOOL,query=QUERY,gold=GOLD,prompt=prompt.text,
        inputs=prompt.ids,token_spans=prompt.spans,answer=ids,trace=trace))
    opt = torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.01)
    history = []
    for step in range(2):
        model.train()
        opt.zero_grad(set_to_none=True)
        ctx = Routing(Positions.build([prompt],[trace]))
        logits = forward(model,blocks,ctx,input_ids=x,use_cache=False).logits
        if not step:
            diff = differences(original,logits.detach())
            assert diff["max_abs"]==0, diff
        ce = answer_loss(logits,labels)
        targets = {(0,"/code"):[0],(0,"/net"):[2]} if args.arm=="E" else None
        bal,op = auxiliary(ctx,args.arm,targets)
        loss = ce+0.01*bal+0.1*op
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        stats = dict(step=step,ce=ce.item(),balance=float(torch.as_tensor(bal).detach()),op=float(torch.as_tensor(op).detach()),norm=float(norm),
            b_norms=[b.B.grad.flatten(1).norm(dim=1).tolist() for b in blocks])
        opt.step()
        history.append(stats)
        del logits,ctx,loss,ce,bal,op
    save(out/"UPDATES.json",dict(initial_diff=diff,steps=history))
    model.eval()
    comparison = compare(model,blocks,prompt,ids,trace)
    save(out/"PARITY.json",comparison)
    if args.qualification:
        nested = codec.prompt(NESTED_TOOL,NESTED_QUERY)
        nested_ids = codec.answer(NESTED_GOLD)
        nested_trace = codec.trajectory(nested,nested_ids)
        save(out/"NESTED_FIXTURE.json",dict(text=nested.text,spans=nested.spans,trace=nested_trace,
            ids=nested_ids,inputs=nested.ids,tool=NESTED_TOOL,query=NESTED_QUERY,gold=NESTED_GOLD))
        save(out/"NESTED_PARITY.json",compare(model,blocks,nested,nested_ids,nested_trace))
    if args.backend_controls:
        from .parity_controls import calibrate_backend
        calibrate_backend(model,blocks,prompt,ids,trace,out,compare)
    outputs = {}
    for flag in (False,True):
        pred = generate(model,blocks,codec,prompt,constrained=flag,details=True,limit=128)
        pred["score"] = score(pred["raw"],GOLD,prompt.spec,capped=pred["finish"]!="eos")
        outputs[str(flag)] = pred
    save(out/"GENERATIONS.json",outputs)
    if args.arm=="B0":
        with torch.no_grad():
            adapter = out/"adapter"
            model.save_pretrained(adapter)
            reference = model(x,use_cache=False).logits
            del model,raw,opt,original,params
            torch.cuda.empty_cache()
            model = reload_standard(fresh(),adapter).eval()
            if args.qualification and not args.fp32:
                install_tiling(model)
            loaded = model(x,use_cache=False).logits
            replay = generate(model,[],codec,prompt,constrained=False,limit=128)
            metrics = differences(reference,loaded)
            save(out/"RELOAD.json",dict(logits=metrics,replay=replay))
            assert metrics["max_abs"]==0 and replay["ids"]==outputs["False"]["ids"]
    if args.numerics:
        from torch.nn.attention import sdpa_kernel, SDPBackend
        if args.arm!="B0":
            del original,opt
        torch.cuda.empty_cache()
        # No optimizer steps or data changes during these within-weight interventions.
        with torch.no_grad():
            for label,fp32,math in (("bf16_no_reduce",False,False),
                                     ("bf16_math",False,True),("fp32_math",True,True)):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
                torch.backends.cuda.matmul.allow_tf32=False
                if fp32:
                    model.float()
                with sdpa_kernel(SDPBackend.MATH) if math else nullcontext():
                    rows = compare(model,blocks,prompt,ids,trace)
                    save(out/(label+".json"),rows)
    rms = max(max(r["cache"]["rel_rms"],r["recompute"]["rel_rms"]) for r in comparison)
    flips = sum(l["full"]!=l["kv"] or l["full"]!=l["recompute"]
                for r in comparison for l in r["layers"].values())
    save(out/"READOUT.json",dict(arm=args.arm,max_rms=rms,ordered_top2_changes=flips,
        argmax_mismatches=sum(not r["cache"]["same_argmax"] for r in comparison),
        peak_mib=torch.cuda.max_memory_reserved()/2**20,seconds=time.monotonic()-started,
        probe_only=True,fixture_hash=fingerprint([TOOL,QUERY,GOLD])))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=["B0","B1","B2","E","I"],required=True)
    parser.add_argument("--seed",type=int,default=20261213)
    parser.add_argument("--model",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--numerics",action="store_true")
    parser.add_argument("--backend-controls",action="store_true")
    parser.add_argument("--qualification",action="store_true")
    parser.add_argument("--fp32",action="store_true")
    args = parser.parse_args()
    if args.qualification:
        from torch.nn.attention import sdpa_kernel,SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            main(args)
    else:
        main(args)
