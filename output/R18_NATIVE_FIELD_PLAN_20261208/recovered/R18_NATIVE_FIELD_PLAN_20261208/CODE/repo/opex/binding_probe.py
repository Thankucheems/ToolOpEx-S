"""Frozen routing on role-swapped, tokenizer-verified equal-bag minimal pairs."""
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


@torch.inference_mode()
def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    source=Path(args.data);manifest=json.loads((source.parent/'MANIFEST.json').read_text())
    assert sha(source)==manifest['sha256'][source.name]
    records=[json.loads(x) for x in source.read_text().splitlines()]
    assert all(r['split']=='DEV_BINDING' for r in records)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=engine.install(AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda'))
    base=torch.load(args.checkpoint,map_location='cpu',weights_only=True);engine.restore(model,base);del base
    delta=torch.load(args.experts,map_location='cpu',weights_only=True)
    assert delta['input']=='evidence' and delta.get('grouping','semantic')=='semantic'
    model.pyramid.experts.load_state_dict(delta['experts'],strict=True)
    model.requires_grad_(False);model.eval()
    object.__setattr__(model,'_expert_input','evidence')
    object.__setattr__(model,'_normalize_expert_input',True)
    object.__setattr__(model,'_copy_enabled',False)
    heads={};hashes={}
    for kind in ('bag','contextual'):
        path=Path(args.routers)/('ROUTER_'+kind+'.pt');saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['kind']==kind
        head=torch.nn.Linear(model.config.hidden_size,3);head.load_state_dict(saved['head'],strict=True)
        head.requires_grad_(False);head.eval();heads[kind]=head;hashes[kind]=sha(path)
    write(out/'LOADED.json',dict(base_sha256=sha(args.checkpoint),experts_sha256=sha(args.experts),router_sha256=hashes,
          data_sha256=sha(source),device=os.environ.get('CUDA_VISIBLE_DEVICES'),trainable_parameters=0))
    built={r['query_id']:items.tokenize_item(items.build_item(r,tok),tok) for r in records}
    pairs=defaultdict(list)
    for row in records:pairs[row['pair_id']].append(row)
    for key,pair in pairs.items():
        assert len(pair)==2 and pair[0]['tool']==pair[1]['tool']
        a,b=[built[r['query_id']] for r in pair]
        assert Counter(a['request_ids'])==Counter(b['request_ids']),('Tokenizer multiset differs',key)
        assert a['schema_fields']==b['schema_fields']
        assert all(pair[0]['operations_by_field'][f]!=pair[1]['operations_by_field'][f] for f in a['schema_fields'])
    features=extract(model,tok,records)
    indices={(m['query_id'],m['field']):i for i,m in enumerate(features['metadata'])}
    labels={(m['query_id'],m['field']):m['target'] for m in features['metadata']}
    predictions={kind:head(features[kind]).argmax(-1) for kind,head in heads.items()}
    scores={kind:classification(pred,features['targets']) for kind,pred in predictions.items()}
    checks=[]
    for key,pair in pairs.items():
        qa,qb=[r['query_id'] for r in pair]
        for field in built[qa]['schema_fields']:
            ia,ib=indices[qa,field],indices[qb,field]
            va,vb=features['bag'][ia],features['bag'][ib]
            torch.testing.assert_close(va,vb,atol=2e-5,rtol=2e-5)
            checks.append(dict(pair_id=key,field=field,max_bag_difference=float((va-vb).abs().max()),
                          bag_prediction_invariant=int(predictions['bag'][ia])==int(predictions['bag'][ib]),
                          contextual_prediction_changes=int(predictions['contextual'][ia])!=int(predictions['contextual'][ib])))
    if all(c['bag_prediction_invariant'] for c in checks):assert scores['bag']['correct']<=scores['bag']['n']//2
    write(out/'REPRESENTATION.json',dict(classification=scores,checks=checks,token_multiset_pairs_verified=len(pairs),
          feature_seconds=features['extraction_seconds'],n_fields=len(features['metadata'])))
    totals=defaultdict(Counter)
    with (out/'PREDICTIONS.jsonl').open('x',encoding='utf-8') as f:
        for row in records:
            q=row['query_id'];item=built[q];oracle=None
            for route in ('oracle','bag','contextual','shared','no_prefix'):
                assignments=[labels[q,field] if route in ('oracle','shared','no_prefix') else int(predictions[route][indices[q,field]]) for field in item['schema_fields']]
                item['expert_assignments']=assignments
                iv=engine.Intervention('shared') if route=='shared' else engine.Intervention(prefix='none') if route=='no_prefix' else engine.Intervention('planned')
                stream=engine.generate(model,tok,item,iv,max_tokens=256)
                if route=='oracle':oracle=(assignments,stream['text'])
                elif route in ('bag','contextual') and assignments==oracle[0]:assert stream['text']==oracle[1]
                result=scoring.evaluate(stream['text'],row['arguments'],row['tool']['parameters'])
                f.write(json.dumps(dict(query_id=q,pair_id=row['pair_id'],variant=row['variant'],route=route,
                      assignments=assignments,stream=stream,result=result),ensure_ascii=False)+'\n');f.flush()
                totals[route].update(n=1,correct=result['raw_typed_exact'],valid=result['valid'],correct_fields=len(result['correct_fields']))
    write(out/'READOUT.json',dict(counts=dict(totals),classification=scores,seconds=time.monotonic()-started,
          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('model','checkpoint','experts','routers','data','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
