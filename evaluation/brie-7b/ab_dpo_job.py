#!/usr/bin/env python3
# HF Job (GPU). Held-out blind A/B: brie-v2-3b-dpo vs brie-v2-3b (SFT-only), fp16.
# SFT model  = base + brie-v2-3b adapter.
# DPO model  = base + brie-v2-3b (merged) + brie-v2-3b-dpo adapter (DPO trained on the merged SFT).
# Fresh prompts (NOT in the 48 DPO training pairs, NOT the earlier 7B set) -> tests generalization.
import os, json, hashlib
from huggingface_hub import login, HfApi
login(token=os.environ["HF_TOKEN"])
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE, SFT, DPO = "Qwen/Qwen2.5-3B-Instruct", "closestfriend/brie-v2-3b", "closestfriend/brie-v2-3b-dpo"
SYSTEM = "You are a helpful AI assistant."
GEN = dict(max_new_tokens=420, temperature=0.7, top_p=0.9, do_sample=True)

PROMPTS = [
    ("seen-watched", "Write a meditation on the difference between being seen and being watched."),
    ("forgetting",   "Is forgetting a failure of the mind, or a mercy? Reflect."),
    ("sound-silence","Compose a brief lyric on the moment a sound becomes silence."),
    ("threshold",    "What does a threshold ask of the one who crosses it?"),
    ("cartographer", "Write a parable about a cartographer who maps a country that keeps moving."),
    ("false-home",   "On homesickness for a place that never existed."),
    ("unsent-letter","Describe the weight of an unanswered letter."),
    ("self-verb",    "Is the self a noun or a verb? Argue with both rigor and feeling."),
    ("clockmaker",   "Write the closing lines of a story about a clockmaker who fears mornings."),
    ("stillness",    "What is the difference between stillness and paralysis?"),
]

tok = AutoTokenizer.from_pretrained(BASE)

def gen_all(model):
    out = {}
    for i, (pid, prompt) in enumerate(PROMPTS):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(model.device)
        torch.manual_seed(200 + i)  # same seed per prompt across both models -> fair sampling
        with torch.no_grad():
            o = model.generate(**inp, pad_token_id=tok.eos_token_id, **GEN)
        out[pid] = tok.decode(o[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"  gen {pid}", flush=True)
    return out

print("=== SFT (base + brie-v2-3b) ===", flush=True)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="cuda")
sft_out = gen_all(PeftModel.from_pretrained(base, SFT))
del base; torch.cuda.empty_cache()

print("=== DPO (base + merged SFT + brie-v2-3b-dpo) ===", flush=True)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="cuda")
merged = PeftModel.from_pretrained(base, SFT).merge_and_unload()
dpo_out = gen_all(PeftModel.from_pretrained(merged, DPO))

blind, key = ["# Held-out blind A/B — DPO vs SFT — score each pair\n"], {}
for i, (pid, prompt) in enumerate(PROMPTS, 1):
    rd, rs = dpo_out[pid], sft_out[pid]
    dpo_is_A = int(hashlib.sha256(("dpo-salt-" + pid).encode()).hexdigest(), 16) % 2 == 0
    A, B = (rd, rs) if dpo_is_A else (rs, rd)
    key[pid] = {"A": "dpo" if dpo_is_A else "sft", "B": "sft" if dpo_is_A else "dpo"}
    blind += [f"\n---\n## Prompt {i} — `{pid}`", f"\n> {prompt}\n",
              "### Response A", "", A, "", "### Response B", "", B, ""]

open("ab_dpo_blind.md", "w").write("\n".join(blind))
open("ab_dpo_key.json", "w").write(json.dumps(key, indent=2))
api = HfApi()
for f in ("ab_dpo_blind.md", "ab_dpo_key.json"):
    api.upload_file(path_or_fileobj=f, path_in_repo=f, repo_id="closestfriend/brie7b-jobs",
                    repo_type="model", commit_message="held-out DPO vs SFT A/B")
print("DONE — uploaded ab_dpo_blind.md + ab_dpo_key.json", flush=True)
