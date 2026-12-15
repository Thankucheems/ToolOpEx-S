import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'repo'))
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from opex import engine
from opex.base_chat_probe import set_lora,extracted_assembly


def test_lora_off_is_exact_original_and_restores_delta():
    torch.manual_seed(31);torch.set_num_threads(2)
    config=LlamaConfig(vocab_size=40,hidden_size=32,intermediate_size=48,num_hidden_layers=14,num_attention_heads=4,num_key_value_heads=2,attention_dropout=0)
    config._attn_implementation='eager';model=LlamaForCausalLM(config).eval();ids=torch.tensor([[1,4,7]])
    with torch.no_grad():original=model(ids).logits.detach().clone()
    model=engine.install(model).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            for name in ('q_proj','v_proj'):getattr(layer.self_attn,name).b.normal_(std=.1)
        saved=[(getattr(layer.self_attn,name),getattr(layer.self_attn,name).b.detach().clone()) for layer in model.model.layers for name in ('q_proj','v_proj')]
        adapted=model(ids).logits.detach().clone();assert not torch.equal(original,adapted)
        set_lora(saved,False);torch.testing.assert_close(model(ids).logits,original,rtol=0,atol=0)
        set_lora(saved,True);torch.testing.assert_close(model(ids).logits,adapted,rtol=0,atol=0)


def test_extraction_sensitivity_is_fixed_single_key_not_answer_repair():
    value,error=extracted_assembly({'x':'```json\n{"x": 4}\n```','y':'Answer: {"y":"AbC"}'})
    assert value=={'x':4,'y':'AbC'} and not error
    for text in ('{"x": 2+2}','{"x":4,"z":5}','{"z":4}','{"x":1,"x":4}'):
        value,error=extracted_assembly({'x':text});assert value is None and 'x' in error
