# /// script
# dependencies = [
#   "torch",
#   "transformers",
#   "peft",
#   "huggingface_hub",
# ]
# ///
"""
Runs INSIDE an HF Job (GPU). Comprehensive held-out generation for brie-v2-7b.

For each of the 72 prompts (57 in-domain reused from the 3B comprehensive set +
15 out-of-domain control), generate BOTH base Qwen2.5-7B-Instruct and the
brie-v2-7b adapter at fp16 on the SAME loaded weights (adapter toggled on/off),
same seed per prompt for fair sampling, using each prompt's own temperature /
max_tokens. Writes comprehensive_eval_7b_<ts>.jsonl with baseline_response /
brie_response (+ lengths) and uploads to closestfriend/brie7b-jobs.

This is the generation half; neutral 3-lab judging happens afterward, locally,
with the validated judge rig. HF auth via HF_TOKEN secret.
"""
import os, json, time
from contextlib import nullcontext
from huggingface_hub import login, hf_hub_download, HfApi

login(token=os.environ["HF_TOKEN"])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE, ADAPTER = "Qwen/Qwen2.5-7B-Instruct", "closestfriend/brie-v2-7b"
SYSTEM = "You are a helpful AI assistant."
REPO = "closestfriend/brie7b-jobs"

prompts_path = hf_hub_download(repo_id=REPO, filename="prompts_72.json")
PROMPTS = json.load(open(prompts_path))
print(f"loaded {len(PROMPTS)} prompts", flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(base, ADAPTER).eval()
print("loaded base + adapter (fp16)", flush=True)

def chat(prompt, temperature, max_tokens, use_adapter, seed):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    torch.manual_seed(seed)  # same seed for brie & base on a given prompt -> fair sampling
    ctx = nullcontext() if use_adapter else model.disable_adapter()
    gen = dict(max_new_tokens=int(max_tokens), do_sample=True,
               temperature=float(temperature), top_p=0.9)
    with torch.no_grad(), ctx:
        out = model.generate(**inputs, pad_token_id=tok.eos_token_id, **gen)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

rows = []
t0 = time.time()
for i, p in enumerate(PROMPTS, 1):
    seed = 1000 + i
    base_r = chat(p["prompt"], p["temperature"], p["max_tokens"], use_adapter=False, seed=seed)
    brie_r = chat(p["prompt"], p["temperature"], p["max_tokens"], use_adapter=True,  seed=seed)
    rows.append({
        "prompt_num": i,
        "config_name": p["config_name"],
        "domain_kind": p["domain_kind"],
        "temperature": p["temperature"],
        "max_tokens": p["max_tokens"],
        "prompt": p["prompt"],
        "baseline_response": base_r,
        "brie_response": brie_r,
        "baseline_length": len(base_r),
        "brie_length": len(brie_r),
    })
    print(f"[{i}/{len(PROMPTS)}] {p['config_name']:22s} base={len(base_r):4d}c brie={len(brie_r):4d}c "
          f"({time.time()-t0:.0f}s)", flush=True)

ts = time.strftime("%Y%m%d_%H%M%S")
out_name = f"comprehensive_eval_7b_{ts}.jsonl"
with open(out_name, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

HfApi().upload_file(path_or_fileobj=out_name, path_in_repo=out_name,
                    repo_id=REPO, repo_type="model")
print(f"DONE — uploaded {out_name} ({len(rows)} pairs) to {REPO}", flush=True)
