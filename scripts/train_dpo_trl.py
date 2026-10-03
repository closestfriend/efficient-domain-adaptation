#!/usr/bin/env python3
"""
TRL DPO training on top of a brie SFT adapter (LoRA), using a chosen/rejected
preference JSONL (e.g. data/preferences_dpo.jsonl distilled from the multi-judge A/B).

DPO is applied AFTER SFT: we merge the SFT adapter into the base to form the policy
init + implicit reference, then train a fresh LoRA on top via DPOTrainer. With a PEFT
config and ref_model=None, TRL uses the merged (new-adapter-disabled) model as the
reference — i.e. the SFT model — which is the correct DPO-after-SFT setup.

Example (CUDA GPU / HF Job):
  python scripts/train_dpo_trl.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --adapter closestfriend/brie-v2-3b \
    --data data/preferences_dpo.jsonl \
    --out runs/brie-v2-3b-dpo \
    --push-to closestfriend/brie-v2-3b-dpo \
    --epochs 3
"""
import argparse, json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from trl import DPOTrainer, DPOConfig


def load_prefs(path: str) -> Dataset:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        # conversational format -> TRL applies the tokenizer chat template
        rows.append({
            "prompt":   [{"role": "user", "content": d["prompt"]}],
            "chosen":   [{"role": "assistant", "content": d["chosen"]}],
            "rejected": [{"role": "assistant", "content": d["rejected"]}],
        })
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Base model (e.g. Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--adapter", required=True, help="SFT adapter to start from (e.g. closestfriend/brie-v2-3b)")
    ap.add_argument("--data", required=True, help="Preference JSONL with prompt/chosen/rejected")
    ap.add_argument("--out", default="runs/brie-dpo")
    ap.add_argument("--push-to", default=None, help="HF repo to push the DPO adapter to")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--bsz", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model)

    # policy init + reference = base + SFT adapter, merged
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    print(f"merged SFT adapter '{args.adapter}' into base; DPO LoRA trains on top", flush=True)

    ds = load_prefs(args.data)
    print(f"{len(ds)} preference pairs loaded", flush=True)

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM")
    cfg = DPOConfig(
        output_dir=args.out, beta=args.beta,
        num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.bsz, gradient_accumulation_steps=args.grad_accum,
        logging_steps=1, save_strategy="no", bf16=torch.cuda.is_available(),
        report_to=[], warmup_ratio=0.1, lr_scheduler_type="cosine",
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=cfg,
                         train_dataset=ds, processing_class=tok, peft_config=lora)
    trainer.train()

    # the pilot signal: is DPO actually separating chosen from rejected?
    rw = [h for h in trainer.state.log_history if "rewards/accuracies" in h]
    if rw:
        h = rw[-1]
        print(f"FINAL rewards/accuracies={h.get('rewards/accuracies')} "
              f"margin={h.get('rewards/margins')} "
              f"chosen={h.get('rewards/chosen')} rejected={h.get('rewards/rejected')}", flush=True)

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    if args.push_to:
        trainer.model.push_to_hub(args.push_to, private=True)
        tok.push_to_hub(args.push_to, private=True)
        print(f"pushed DPO adapter -> {args.push_to}", flush=True)
    print("DPO DONE", flush=True)


if __name__ == "__main__":
    main()
