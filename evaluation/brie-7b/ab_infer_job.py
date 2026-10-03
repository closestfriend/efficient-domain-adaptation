#!/usr/bin/env python3
# Runs INSIDE an HF Job (GPU). Blind A/B: brie-v2-7b adapter vs base Qwen2.5-7B-Instruct,
# BOTH at fp16 on the same loaded weights (adapter toggled on/off) -> purest "did the FT land"
# test, no quantization. Writes ab_blind.md + ab_key.json and uploads to closestfriend/brie7b-jobs.
import os, json, hashlib
from contextlib import nullcontext
from huggingface_hub import login, HfApi
login(token=os.environ["HF_TOKEN"])

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE, ADAPTER = "Qwen/Qwen2.5-7B-Instruct", "closestfriend/brie-v2-7b"
SYSTEM = "You are a helpful AI assistant."
GEN = dict(max_new_tokens=420, temperature=0.7, top_p=0.9, do_sample=True)

PROMPTS = [
    ("waiting",     "Write a short meditation on the experience of waiting, in a phenomenological register."),
    ("withdrawal",  "What does it mean for a thing to 'withdraw' from us? Reflect briefly but deeply."),
    ("dusk-self",   "Compose a short lyrical passage on the dissolution of the self at dusk."),
    ("boredom",     "Is boredom a mood that reveals something about Being? Make the case in a few paragraphs."),
    ("shadow",      "Write a parable about a person who trades their shadow for certainty."),
    ("solitude",    "Reflect on the difference between solitude and loneliness."),
    ("nostalgia",   "Describe the texture of nostalgia without using the words 'memory' or 'remember'."),
    ("the-face",    "On the ethics of the face: what does another's gaze demand of us?"),
    ("silence",     "Write the opening of an essay arguing that silence is a form of speech."),
    ("naming",      "What is lost when we name something? Answer with both rigor and feeling."),
    ("last-museum", "A creative fragment: the last museum on Earth, and its only remaining visitor."),
    ("repetition",  "Meditate on repetition — is it a kind of death, or the only path to the new?"),
]

tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(base, ADAPTER).eval()
print("loaded base + adapter (fp16)", flush=True)

def chat(prompt, use_adapter, seed):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    torch.manual_seed(seed)  # same seed for brie & base on a given prompt -> fair sampling
    ctx = nullcontext() if use_adapter else model.disable_adapter()
    with torch.no_grad(), ctx:
        out = model.generate(**inputs, pad_token_id=tok.eos_token_id, **GEN)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

blind, key = ["# Blind A/B (fp16) — brie vs base, score each pair\n"], {}
for i, (pid, prompt) in enumerate(PROMPTS, 1):
    print(f"[{i}/{len(PROMPTS)}] {pid}", flush=True)
    rb = chat(prompt, use_adapter=True,  seed=100 + i)   # brie
    ra = chat(prompt, use_adapter=False, seed=100 + i)   # base
    brie_is_A = int(hashlib.sha256(("brie-salt-" + pid).encode()).hexdigest(), 16) % 2 == 0
    A, B = (rb, ra) if brie_is_A else (ra, rb)
    key[pid] = {"A": "brie" if brie_is_A else "base", "B": "base" if brie_is_A else "brie"}
    blind += [f"\n---\n## Prompt {i} — `{pid}`", f"\n> {prompt}\n",
              "### Response A", "", A, "", "### Response B", "", B, ""]

open("ab_blind.md", "w").write("\n".join(blind))
open("ab_key.json", "w").write(json.dumps(key, indent=2))

api = HfApi()
for f in ("ab_blind.md", "ab_key.json"):
    api.upload_file(path_or_fileobj=f, path_in_repo=f, repo_id="closestfriend/brie7b-jobs",
                    repo_type="model", commit_message="A/B fp16 inference results")
print("DONE — uploaded ab_blind.md + ab_key.json to closestfriend/brie7b-jobs", flush=True)
