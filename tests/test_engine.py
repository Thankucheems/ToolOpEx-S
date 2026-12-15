import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repo"))
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from opex import engine
from operation_pyramid import runtime as legacy


def fixture():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    config = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=14, num_attention_heads=4, num_key_value_heads=2,
                         attention_dropout=0.0)
    config._attn_implementation = "eager"
    model = engine.install(LlamaForCausalLM(config)).eval()
    with torch.no_grad():
        model.pyramid.copy_mix.fill_(0.1)
        for e in model.pyramid.experts:
            e.weight.normal_(std=0.05)
    item = dict(spec_ids=[[3,4],[5,6]], request_ids=[7,8,9], prompt_ids=[1,3,4,5,6,7,8,9],
                answer_ids=[10,11,12,2], schema_fields=["x","y"], fields=["x"],
                labels={"x":{"action":"infer_number"}})
    return model, item


def test_teacher_cache_and_legacy_parity():
    model, item = fixture()
    for route in ("soft", "gold_legacy"):
        with torch.no_grad():
            expected, _ = legacy.build_inputs(model, item, specialize=route == "gold_legacy")
            actual, aux = engine.teacher(model, item, engine.Intervention(route))
            cached, cached_mixed = engine.cached_logits(model, item, engine.Intervention(route))
            mixed = engine.mixed_distribution(model, aux["answer_hidden"], actual, aux)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual, cached, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(mixed, cached_mixed, atol=2e-6, rtol=2e-5)


def test_prefix_intervention_and_masked_control():
    model, item = fixture()
    with torch.no_grad():
        shared, _ = engine.teacher(model, item, engine.Intervention("shared"))
        off, _ = engine.teacher(model, item, engine.Intervention("force_infer", scale=0))
        on, _ = engine.teacher(model, item, engine.Intervention("force_infer"))
        none, _ = engine.teacher(model, item, engine.Intervention(prefix="none"))
        masked, _ = engine.teacher(model, item, engine.Intervention(prefix="masked"))
    torch.testing.assert_close(shared, off)
    assert (shared-on).abs().max() > 1e-5
    torch.testing.assert_close(none, masked, atol=2e-6, rtol=2e-5)


def test_distribution_constraints_and_freezing():
    model, item = fixture()
    assert all(not getattr(layer.self_attn, name).base[0].weight.requires_grad
               for layer in model.model.layers for name in ("q_proj","v_proj"))
    logits, aux = engine.teacher(model, item, engine.Intervention())
    allowed = torch.ones_like(logits, dtype=torch.bool)
    allowed[:,7:10] = False  # mask every copy source after mixture
    probs = engine.mixed_distribution(model, aux["answer_hidden"], logits, aux, allowed)
    assert not probs[:,7:10].any()
    torch.testing.assert_close(probs.sum(-1), torch.ones(len(logits)))


def test_dispatch_conventions_explicit():
    model,item=fixture()
    assert engine.gold_classes(item,"legacy")==[2,0]
    assert engine.gold_classes(item,"router")==[2,3]
    a=engine.prepare(model,item,engine.Intervention("gold_legacy"))
    b=engine.prepare(model,item,engine.Intervention("gold_router"))
    assert a['gates'].tolist()==[[1,0,0],[0,0,0]]
    assert b['gates'].tolist()==[[1,0,0],[0,1,0]]
    changed=engine.prepare(model,item,engine.Intervention('shared',field_overrides=((1,2),)))
    shared=engine.prepare(model,item,engine.Intervention('shared'))
    torch.testing.assert_close(changed['prefix'][0],shared['prefix'][0])
    assert (changed['prefix'][1]-shared['prefix'][1]).abs().max()>1e-5


def test_conditioned_expert_and_frozen_training():
    model,item=fixture();item['expert_assignments']=[0,1]
    changed=dict(item,request_ids=[12,15,18])
    model._normalize_expert_input=True
    a=engine.prepare(model,item,engine.Intervention('planned'))
    b=engine.prepare(model,changed,engine.Intervention('planned'))
    torch.testing.assert_close(a['residuals'],b['residuals'])
    model._expert_input='evidence'
    a=engine.prepare(model,item,engine.Intervention('planned'))
    b=engine.prepare(model,changed,engine.Intervention('planned'))
    assert (a['residuals']-b['residuals']).abs().max()>1e-5
    # Existing evidence uses token embeddings without positions: a bag of tokens.
    permuted=dict(item,request_ids=list(reversed(item['request_ids'])))
    bag=engine.prepare(model,permuted,engine.Intervention('planned'))
    torch.testing.assert_close(a['residuals'],bag['residuals'],atol=2e-6,rtol=2e-5)
    model.requires_grad_(False)
    for expert in model.pyramid.experts:
        expert.requires_grad_(True)
        torch.nn.init.zeros_(expert.weight)
    logits,_=engine.teacher(model,item,engine.Intervention('planned'))
    control,_=engine.teacher(model,item,engine.Intervention('shared'))
    torch.testing.assert_close(logits,control,atol=0,rtol=0)
    logits.square().mean().backward()
    assert model.pyramid.experts[0].weight.grad.norm()>0
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('pyramid.experts'))


def test_context_cache_training_gradient(tmp_path):
    from opex.train_controlled import cache_context
    model,item=fixture()
    item=dict(item,query_id='cache-case',schema_fields=['x'],spec_ids=item['spec_ids'][:1],expert_assignments=[0])
    cache_context(model,{'TRAIN':[item]},tmp_path)
    model._expert_input='contextual'
    logits,_=engine.teacher(model,item,engine.Intervention('planned'))
    logits.square().mean().backward()
    assert model.pyramid.experts[0].weight.grad.norm()>0


def test_residual_mean_decomposition():
    model,item=fixture()
    full=engine.prepare(model,item,engine.Intervention('soft'))['residuals']
    model._residual_means=full.mean(0).detach()
    model._residual_edit='mean'
    mean=engine.prepare(model,item,engine.Intervention('soft'))['residuals']
    model._residual_edit='centered'
    centered=engine.prepare(model,item,engine.Intervention('soft'))['residuals']
    torch.testing.assert_close(full,mean+centered)
    torch.testing.assert_close(mean[0],mean[1])


def test_constant_expert_freezing_invariance_and_checkpoint():
    model,item=fixture();model.requires_grad_(False)
    engine.configure_experts(model,'constant')
    model._expert_input='evidence';item['expert_assignments']=[0,1]
    with torch.no_grad():
        model.pyramid.experts[0].gain.fill_(12)
        model.pyramid.experts[1].gain.fill_(9)
    before,_=engine.teacher(model,item,engine.Intervention('planned'))
    shared,_=engine.teacher(model,item,engine.Intervention('shared'))
    torch.testing.assert_close(before,shared,atol=0,rtol=0)
    optimizer=torch.optim.AdamW(model.pyramid.experts.parameters(),lr=0.01)
    before.square().mean().backward();optimizer.step()
    assert model.pyramid.experts[0].weight.grad.norm()>0
    assert model.pyramid.experts[1].weight.grad.norm()>0
    assert not model.pyramid.experts[2].weight.grad.any()
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('pyramid.experts'))
    a=engine.prepare(model,item,engine.Intervention('planned'))
    b=engine.prepare(model,dict(item,request_ids=[15,19,21]),engine.Intervention('planned'))
    torch.testing.assert_close(a['residuals'],b['residuals'],atol=0,rtol=0)
    assert not torch.allclose(a['states'],b['states'])
    after,_=engine.teacher(model,item,engine.Intervention('shared'))
    torch.testing.assert_close(shared,after,atol=0,rtol=0)
    state={k:v.clone() for k,v in model.pyramid.experts.state_dict().items()}
    engine.configure_experts(model,'constant')
    model.pyramid.experts.load_state_dict(state,strict=True)
    restored=engine.prepare(model,item,engine.Intervention('planned'))
    torch.testing.assert_close(a['prefix'],restored['prefix'],atol=0,rtol=0)


def test_target_prefix_keeps_selected_state_and_no_prefix_control():
    model,item=fixture()
    full=engine.prepare(model,item,engine.Intervention('shared'))
    target=engine.prepare(model,item,engine.Intervention('shared',prefix_fields=(1,)))
    torch.testing.assert_close(target['prefix'],full['prefix'][1:2],atol=0,rtol=0)
    torch.testing.assert_close(target['inputs'][0,1:],full['inputs'][0,2:],atol=0,rtol=0)
    a,_=engine.teacher(model,item,engine.Intervention(prefix='none'))
    b,_=engine.teacher(model,item,engine.Intervention(prefix='none',prefix_fields=(1,)))
    torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_target_prefix_isolates_other_field_route():
    model,item=fixture();item['expert_assignments']=[0,1]
    for target in (0,1):
        changed=dict(item,expert_assignments=list(item['expert_assignments']))
        changed['expert_assignments'][1-target]=2
        iv=engine.Intervention('planned',prefix_fields=(target,))
        a,_=engine.teacher(model,item,iv);b,_=engine.teacher(model,changed,iv)
        torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_global_pool_and_constant_only_contract():
    model,item=fixture();engine.configure_experts(model,'constant')
    with torch.no_grad():model.pyramid.experts[0].weight.normal_()
    item['expert_assignments']=[0,0]
    full=engine.prepare(model,item,engine.Intervention('planned'))
    pooled=engine.prepare(model,item,engine.Intervention('planned',prefix_pool='mean'))
    torch.testing.assert_close(pooled['prefix'],full['prefix'].mean(0,keepdim=True))
    constant=engine.prepare(model,item,engine.Intervention('planned',prefix_pool='mean',state_scale=0))
    torch.testing.assert_close(constant['prefix'][0],model.pyramid.experts[0].weight)
    single=dict(item,spec_ids=item['spec_ids'][:1],schema_fields=['x'],expert_assignments=[0])
    a,_=engine.teacher(model,single,engine.Intervention('planned'))
    b,_=engine.teacher(model,single,engine.Intervention('planned',prefix_pool='mean'))
    torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_target_training_updates_only_selected_bank_with_original_field_index():
    from opex.train_controlled import intervention
    model,item=fixture();model.requires_grad_(False);engine.configure_experts(model,'constant')
    item.update(expert_assignments=[0,1],supervision_field_index=1,target_prefix_fields=(1,))
    iv=intervention(item)
    logits,_=engine.teacher(model,item,iv)
    cached,_=engine.cached_logits(model,item,iv)
    torch.testing.assert_close(logits,cached,atol=2e-5,rtol=2e-5)
    logits.square().mean().backward()
    assert model.pyramid.experts[1].weight.grad.norm()>0
    assert not model.pyramid.experts[0].weight.grad.any()
    assert not model.pyramid.experts[2].weight.grad.any()
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('pyramid.experts'))


def test_optional_stop_ids_preserve_legacy_and_stop_chat_turns(monkeypatch):
    model,item=fixture()
    class Tokenizer:
        eos_token_id=2
        def decode(self,tokens,**kwargs):return ','.join(map(str,tokens))
    def forced(model,hidden,logits,context,*args,**kwargs):
        result=torch.zeros_like(logits);result[:,31]=1;return result
    monkeypatch.setattr(engine,'mixed_distribution',forced)
    original=engine.generate(model,Tokenizer(),item,engine.Intervention(prefix='none'),max_tokens=3)
    assert original['text']=='31,31,31' and not original['terminated'] and 'stop_token_id' not in original
    explicit=engine.generate(model,Tokenizer(),item,engine.Intervention(prefix='none'),max_tokens=3,stop_token_ids=[2])
    assert explicit['text']==original['text'] and explicit['stop_token_id'] is None
    chat=engine.generate(model,Tokenizer(),item,engine.Intervention(prefix='none'),max_tokens=3,stop_token_ids=[2,31])
    assert chat['text']=='' and chat['terminated'] and chat['output_tokens']==1 and chat['stop_token_id']==31
