"""B0 has no access to routing or operation labels."""
from peft import LoraConfig, get_peft_model, PeftModel
import torch


def standard(model, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
            lora_dropout=0.0,bias="none",target_modules=["q_proj","v_proj"]))
    trainable = []
    for name,param in model.named_parameters():
        if param.requires_grad:
            assert any(f".self_attn.{q}_proj.lora_{a}.default.weight" in name
                       for q in ("q","v") for a in ("A","B")), name
            param.data = param.data.float()
            trainable.append(name)
    assert len(trainable) == 4*model.config.num_hidden_layers
    return model


def reload_standard(model, folder):
    loaded = PeftModel.from_pretrained(model,str(folder),is_trainable=False)
    # PEFT 0.7.1 initially casts the adapter to the base dtype. Re-read its
    # original FP32 values after restoring the dtype used during training.
    low = [p for n,p in loaded.named_parameters() if ".lora_" in n and p.dtype!=torch.float32]
    if low:
        for p in low:
            p.data = p.data.float()
        loaded.load_adapter(str(folder),adapter_name="default",is_trainable=False)
    return loaded


def answer_loss(logits,labels):
    # labels at token coordinates, including EOS. Do the causal shift exactly once.
    target = labels[:,1:]
    counts = (target!=-100).sum(1)
    if not bool((counts>0).all()):
        raise ValueError("empty target")
    idx = torch.where(target!=-100)
    losses = torch.nn.functional.cross_entropy(logits[idx].float(),target[idx],reduction="none")
    return (losses/counts[idx[0]]).sum()/len(counts)
