"""Remote CPU-only provenance probe. Send source on stdin with CUDA hidden."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from importlib import metadata

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
model = Path("/user_home/<SERVER_USER>/.cache/modelscope/hub/models/LLM-Research/Llama-3___2-3B-Instruct")
versions = {n: metadata.version(n) for n in (
    "peft", "transformers", "torch", "accelerate", "tokenizers", "safetensors",
    "huggingface_hub", "numpy", "jsonschema")}
index = json.loads((model / "model.safetensors.index.json").read_text())
files = set(index["weight_map"].values()) | {
    "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "special_tokens_map.json", "model.safetensors.index.json"}
hashes = {}
for name in sorted(files):
    with (model / name).open("rb") as stream:
        hashes[name] = hashlib.file_digest(stream,"sha256").hexdigest()
report = dict(model=str(model), files=hashes, python=sys.version, platform=platform.platform(),
              packages=versions, revision=(model / ".mv").read_text().strip(),
              config=json.loads((model / "config.json").read_text()))
try:
    import torch
    from transformers import AutoTokenizer, LlamaForCausalLM
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    report["runtime"] = dict(torch=torch.__version__, cuda=torch.version.cuda,
        tokenizer=type(tok).__name__, tokenizer_size=len(tok), eos=tok.eos_token_id,
        chat_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest())
    from peft import LoraConfig, get_peft_model, PeftModel
    from transformers import LlamaConfig
    tiny = LlamaForCausalLM(LlamaConfig(vocab_size=128,hidden_size=32,
        num_attention_heads=4,num_key_value_heads=2,intermediate_size=64,num_hidden_layers=2))
    model = get_peft_model(tiny,LoraConfig(r=8,lora_alpha=16,
        target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    report["peft_test"] = list(model(torch.tensor([[2,4,8]])).logits.shape)
except Exception:
    import traceback
    report["error"] = traceback.format_exc()
print(json.dumps(report))
