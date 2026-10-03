#!/usr/bin/env python3
"""
Training script for Brie on Qwen3.5-4B
Part of Option C architecture comparison study:
  - Qwen 2.5 7B  (runpod_train.py --model 7b)  ✅ COMPLETE
  - Qwen3.5 4B   (this script)
  - Qwen3.5 9B   (train_brie_qwen35_9b.py)

Qwen3.5 notes:
  - Architecture: qwen3_5 (Gated Delta Networks + sparse MoE)
  - Released: March 2, 2026 — too new for raw TRL/PEFT (modeling bugs)
  - SOLUTION: Unsloth FastLanguageModel — patches qwen3_5 modeling issues,
    1.5x faster, 50% less VRAM than FA2. Official Qwen3.5 support confirmed.
  - enable_thinking=False suppresses <think>...</think> during SFT
  - bf16 LoRA fits in ~10GB VRAM at 4B scale (H100 has 80GB, no sweat)

Requires: pip install unsloth
"""
import json
import torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel

MODEL_ID   = "Qwen/Qwen3.5-4B"
OUTPUT_DIR = "runs/brie-qwen35-4b"
DATA_TRAIN = "data/sft.jsonl"
DATA_VAL   = "data/sft.val.jsonl"

print("=" * 60)
print("BRIE - QWEN3.5-4B TRAINING (Unsloth)")
print("Option C Architecture Comparison Study")
print("=" * 60)

# ── CUDA info ──────────────────────────────────────────────
if torch.cuda.is_available():
    print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version:   {torch.version.cuda}")
    print(f"VRAM:           {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("WARNING: CUDA not available — will be very slow!")

# ── Load model via Unsloth ─────────────────────────────────
# FastLanguageModel patches the qwen3_5 modeling bugs that break raw TRL/PEFT
# load_in_16bit=True → bf16 LoRA (recommended for Qwen3.5 dense models)
# MoE QLoRA (4bit) is NOT recommended per Unsloth docs — use 16bit
print(f"\nLoading model: {MODEL_ID} via Unsloth FastLanguageModel...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_ID,
    max_seq_length=2048,
    load_in_4bit=False,
    load_in_16bit=True,
    full_finetuning=False,
)

# ── Attach LoRA adapters ───────────────────────────────────
# r=16, alpha=32 consistent with brie-v2-7b for fair comparison
# dropout=0.05 consistent with 3B/4B scale (7B uses 0.1)
# use_gradient_checkpointing="unsloth" — their custom implementation,
# reduces VRAM further and handles Qwen3.5's longer context cleanly
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# ── Load & format data ─────────────────────────────────────
print("\nLoading datasets...")
with open(DATA_TRAIN) as f:
    train_data = [json.loads(line) for line in f if line.strip()]
with open(DATA_VAL) as f:
    val_data = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(train_data)} training, {len(val_data)} validation examples")

# enable_thinking=False: suppresses <think>...</think> CoT tokens during SFT
# Critical — thinking tokens in labels corrupt the training signal
print("Formatting with chat template (enable_thinking=False)...")
def fmt(rows):
    out = []
    for row in rows:
        if "messages" in row:
            text = tokenizer.apply_chat_template(
                row["messages"],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            out.append({"text": text})
    return out

train_ds = Dataset.from_list(fmt(train_data))
val_ds   = Dataset.from_list(fmt(val_data))
print(f"Formatted {len(train_ds)} training, {len(val_ds)} validation examples")

# ── Training config ────────────────────────────────────────
# 2 epochs (consistent with 3B — 4B scale mirrors that decision)
# bsz=1 required for Qwen3.5 (batch>1 triggers 5D attention mask bug in base transformers)
# grad_accum=8 → effective batch size 8, same as brie-v2-7b
estimated_steps = len(train_ds) * 2 // 8

sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=2,
    per_device_train_batch_size=1,       # must be 1 for Qwen3.5
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,       # effective batch = 8
    gradient_checkpointing=False,        # Unsloth handles this via use_gradient_checkpointing above
    learning_rate=2e-4,
    lr_scheduler_type="linear",
    warmup_steps=20,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_steps=100,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="none",
    dataset_text_field="text",
    max_seq_length=2048,
    packing=False,
    bf16=True,
)

print("\n" + "=" * 60)
print("TRAINING CONFIGURATION")
print("=" * 60)
print(f"  Model:               {MODEL_ID}")
print(f"  Loader:              Unsloth FastLanguageModel")
print(f"  Architecture:        qwen3_5 (Gated Delta Net + MoE)")
print(f"  Thinking mode:       DISABLED (enable_thinking=False)")
print(f"  Epochs:              2")
print(f"  Batch size:          1 (per device) — Qwen3.5 requirement")
print(f"  Gradient accum:      8 steps")
print(f"  Effective batch:     8")
print(f"  Learning rate:       2e-4")
print(f"  LoRA:                r=16, alpha=32, dropout=0.05")
print(f"  Grad checkpointing:  unsloth (custom implementation)")
print(f"  Estimated steps:     ~{estimated_steps}")
print(f"  Output:              {OUTPUT_DIR}/")
print(f"  Device:              {'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
print(f"  Mixed precision:     bf16")
print("=" * 60)
print()

# ── Train ──────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=sft_config,
    train_dataset=train_ds,
    eval_dataset=val_ds,
)

print("Starting training...")
print("=" * 60)
trainer.train()
print("=" * 60)
print("Training complete!")

# ── Save ───────────────────────────────────────────────────
print("\nSaving final model...")
trainer.save_model()
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to: {OUTPUT_DIR}/")

print("\nBrie (Qwen3.5-4B) training complete!")
print("\nNext steps:")
print(f"  1. Push to HuggingFace: closestfriend/brie-qwen35-4b")
print(f"  2. Run eval: python judge_multi_provider.py --model {OUTPUT_DIR}")
print(f"  3. Compare results against Qwen 2.5 7B and Qwen3.5 9B")
