"""Explicit prefix/dispatch engine for reproducible OP13 interventions.

Compatible with inherited state dictionaries. No inherited deployment imports.
Training and cached decoding share the same prefix preparation and position policy.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from operation_pyramid import runtime as legacy


@dataclass(frozen=True)
class Intervention:
    route: str = "soft"
    scale: float = 1.0
    prefix: str = "normal"  # normal, none, zero, masked
    field_overrides: tuple = ()  # (field index, expert index); -1 disables that field
    prefix_fields: tuple | None = None  # None keeps every field prefix
    prefix_pool: str = 'none'  # 'mean' emits one global prefix token
    state_scale: float = 1.0


class ConstantResidual(torch.nn.Module):
    """One learned vector; gain fixes its optimization scale, not its input."""
    def __init__(self, hidden_size):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(hidden_size))
        self.register_buffer('gain', torch.ones(()))

    def forward(self, inputs):
        return (self.gain * self.weight).expand(len(inputs), -1)


def configure_experts(model, form='dense'):
    if form == 'constant':
        model.pyramid.experts = torch.nn.ModuleList([
            ConstantResidual(model.config.hidden_size) for _ in range(3)
        ]).to(device=model.device, dtype=torch.float32)
    elif form != 'dense':
        raise ValueError('Unknown expert form: '+form)


def install(model, seed=20261120):
    # Freeze before unregistered legacy LoRA.base list hides original Q/V weights.
    model.requires_grad_(False)
    device = model.get_input_embeddings().weight.device
    for layer in model.model.layers:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, legacy.LoRA(getattr(layer.self_attn, name)).to(device))
    torch.manual_seed(seed)
    if not hasattr(model.config, "head_dim"):
        model.config.head_dim = model.config.hidden_size // model.config.num_attention_heads
    model.pyramid = legacy.PyramidComposer(model.model.layers[13], model.config).to(device)
    return model


def restore(model, checkpoint):
    model.pyramid.load_state_dict(checkpoint["pyramid"], strict=True)
    with torch.no_grad():
        for key, value in checkpoint["lora"].items():
            li, name, ab = key.split(".")
            target = getattr(getattr(model.model.layers[int(li)].self_attn, name), ab)
            target.copy_(value.to(target.device, target.dtype))


def gold_classes(item, convention="legacy"):
    out = []
    for field in item["schema_fields"]:
        action = (item["labels"].get(field) or {"action": "base_copy"})["action"]
        if action == "default_omit" or (convention == "router" and field not in item["fields"]):
            action = "inclusion_negative"
        out.append(legacy.CLASSES.index(action))
    return out


def prepare(model, item, intervention):
    emb = model.get_input_embeddings()
    device = emb.weight.device
    spec, request = legacy.embeddings_for(model, item)
    spec32, req32 = spec.float(), request.float()
    initial = model.pyramid.field_states(spec32)
    read, attention = model.pyramid.evidence(initial, req32)
    states = initial + read
    logits = model.pyramid.router(states)
    probabilities = logits.softmax(-1)
    route = intervention.route
    if route == "soft":
        gates = torch.stack([probabilities[:, legacy._class_indices_of(name)].sum(-1)
                             for name in legacy.EXPERTS], -1)
    elif route == "shared":
        gates = states.new_zeros((len(states), len(legacy.EXPERTS)))
    elif route == "planned":
        # Controlled corpus oracle routing: explicit metadata, never inferred from output.
        assignments = item['expert_assignments']
        assert len(assignments) == len(states)
        gates = states.new_tensor([[float(index == expert) for expert in range(3)] for index in assignments])
    elif route.startswith("force_"):
        index = legacy.EXPERTS.index(route.removeprefix("force_"))
        gates = states.new_zeros((len(states), len(legacy.EXPERTS)))
        gates[:, index] = 1
    else:
        if route == "predicted":
            classes = probabilities.argmax(-1).tolist()
        elif route in ("gold_legacy", "gold_router"):
            classes = gold_classes(item, route.removeprefix("gold_"))
        else:
            raise ValueError(f"Unknown route: {route}")
        gates = states.new_tensor([[float(legacy.CLASS_TO_EXPERT.get(legacy.CLASSES[c]) == name)
                                    for name in legacy.EXPERTS] for c in classes])
    if intervention.field_overrides:
        gates = gates.clone()
        for field, expert in intervention.field_overrides:
            gates[field] = 0
            if expert >= 0: gates[field, expert] = 1
    input_kind = getattr(model,'_expert_input','schema')
    if input_kind == 'schema': expert_input = spec32
    elif input_kind == 'evidence': expert_input = states
    elif input_kind == 'contextual':
        assert len(states)==1, 'Contextual prompt input currently defined for single-field controlled tasks'
        expert_input = model._contextual_cache[item['query_id']].to(device=device,dtype=torch.float32).clone()[None]
    else: raise ValueError('Unknown expert input: '+input_kind)
    if getattr(model,'_normalize_expert_input',False):
        expert_input = expert_input / expert_input.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-6)
    residuals = torch.stack([expert(expert_input) for expert in model.pyramid.experts], 1)
    edit = getattr(model,'_residual_edit','full')
    if edit in ('mean','centered'):
        means = model._residual_means.to(residuals)[None]
        residuals = means.expand_as(residuals) if edit=='mean' else residuals-means
    elif edit != 'full': raise ValueError('Unknown residual edit: '+edit)
    residual = (gates.unsqueeze(-1) * residuals).sum(1)
    prefix = intervention.state_scale * states + intervention.scale * residual
    if intervention.prefix_fields is not None:
        selected=intervention.prefix_fields
        assert selected and len(set(selected))==len(selected)
        assert all(0<=i<len(prefix) for i in selected)
        prefix=prefix[list(selected)]
    if intervention.prefix_pool=='mean':
        assert len(prefix)>0
        prefix=prefix.mean(0,keepdim=True)
    elif intervention.prefix_pool!='none':raise ValueError('Unknown prefix pooling: '+intervention.prefix_pool)
    prefix=prefix.to(emb.weight.dtype)
    mode = intervention.prefix
    if mode == "none":
        prefix = prefix[:0]
    elif mode in ("zero", "masked"):
        prefix = torch.zeros_like(prefix)
    elif mode != "normal":
        raise ValueError(f"Unknown prefix: {mode}")
    prompt_ids = torch.tensor(item["prompt_ids"], device=device)
    inputs = torch.cat([prefix, emb(prompt_ids)], 0)[None]
    mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=device)
    if mode == "masked":
        mask[:, :len(prefix)] = 0
    return dict(inputs=inputs, mask=mask, prefix=prefix, states=states,
                residuals=residuals, expert_input=expert_input, gates=gates, router=logits, attention=attention,
                inclusion=model.pyramid.presence_logits(spec, request), request=request,
                request_ids=torch.tensor(item["request_ids"], device=device))


def positions(mask):
    return (mask.long().cumsum(-1) - 1).clamp_min(0)


def teacher(model, item, intervention):
    context = prepare(model, item, intervention)
    emb = model.get_input_embeddings()
    answer = torch.tensor(item["answer_ids"][:-1], device=emb.weight.device)
    inputs = torch.cat([context["inputs"], emb(answer)[None]], 1)
    mask = F.pad(context["mask"], (0, len(answer)), value=1)
    hidden = model.model(inputs_embeds=inputs, attention_mask=mask,
                         position_ids=positions(mask), use_cache=False).last_hidden_state
    hidden = hidden[0, context["inputs"].shape[1] - 1:]
    return model.lm_head(hidden).float(), dict(context, answer_hidden=hidden)


def mixed_distribution(model, hidden, logits, context, allowed=None):
    probabilities = logits.float().softmax(-1)
    if getattr(model,'_copy_enabled',True):
        mix = model.pyramid.copy_mix
        if not bool(torch.isfinite(mix)) or not 0 <= float(mix.detach()) <= 1:
            raise ValueError("copy_mix must be finite and in [0,1]")
        keys = model.pyramid.copy_key(context["request"].float())
        scores = model.pyramid.copy_query(hidden.float()) @ keys.T
        pointer = torch.zeros_like(probabilities)
        pointer.scatter_add_(-1, context["request_ids"].expand_as(scores), scores.softmax(-1))
        gate = torch.sigmoid(model.pyramid.copy_gate(hidden.float())) * mix
        probabilities = (1 - gate) * probabilities + gate * pointer
    if allowed is not None:
        probabilities = probabilities * allowed.to(probabilities.dtype)
        mass = probabilities.sum(-1, keepdim=True)
        if (mass <= 0).any():
            raise ValueError("No allowed probability mass")
        probabilities = probabilities / mass
    return probabilities


@torch.inference_mode()
def cached_logits(model, item, intervention):
    """Replay gold answer history; no free-running decoding confound."""
    context = prepare(model, item, intervention)
    inputs, mask = context["inputs"], context["mask"]
    past = None
    logits, mixed = [], []
    for token in item["answer_ids"]:
        pos = positions(mask)[:, -inputs.shape[1]:]
        result = model.model(inputs_embeds=inputs, attention_mask=mask, position_ids=pos,
                             past_key_values=past, use_cache=True, return_dict=True)
        hidden = result.last_hidden_state[:, -1]
        current = model.lm_head(hidden).float()
        logits.append(current[0])
        mixed.append(mixed_distribution(model, hidden, current, context)[0])
        past = result.past_key_values
        inputs = model.get_input_embeddings()(torch.tensor([[token]], device=hidden.device))
        mask = F.pad(mask, (0, 1), value=1)
    return torch.stack(logits), torch.stack(mixed)


@torch.inference_mode()
def generate(model, tokenizer, item, intervention, max_tokens=512, stop_token_ids=None):
    # Existing experiments retain the original single-token stopping contract.
    stops = {tokenizer.eos_token_id} if stop_token_ids is None else set(stop_token_ids)
    assert stops and all(isinstance(t,int) and t>=0 for t in stops)
    context = prepare(model, item, intervention)
    inputs, mask = context["inputs"], context["mask"]
    past, generated = None, []
    for _ in range(max_tokens):
        result = model.model(inputs_embeds=inputs, attention_mask=mask,
                             position_ids=positions(mask)[:, -inputs.shape[1]:],
                             past_key_values=past, use_cache=True, return_dict=True)
        hidden = result.last_hidden_state[:, -1]
        logits = model.lm_head(hidden).float()
        token = int(mixed_distribution(model, hidden, logits, context).argmax(-1).item())
        generated.append(token)
        if token in stops:
            break
        past = result.past_key_values
        inputs = model.get_input_embeddings()(torch.tensor([[token]], device=hidden.device))
        mask = F.pad(mask, (0, 1), value=1)
    ended = bool(generated and generated[-1] in stops)
    output = dict(text=tokenizer.decode(generated[:-1] if ended else generated, skip_special_tokens=False),
                terminated=ended, input_tokens=context["inputs"].shape[1], output_tokens=len(generated),
                inclusion_probs=context["inclusion"].sigmoid().tolist(),
                dispatch_gates=context["gates"].tolist())
    if stop_token_ids is not None:output['stop_token_id']=generated[-1] if ended else None
    return output
