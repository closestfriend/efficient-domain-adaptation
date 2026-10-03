#!/usr/bin/env python3
"""
Training script for Brie v3 on Qwen3-0.6B
Based on Brie v2 training methodology, adapted for Qwen3
"""
from datasets import Dataset
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from transformers import AutoTokenizer
import json
import torch

print("="*60)
print("BRIE V3 - QWEN3-0.6B TRAINING")
print("="*60)

# Verify CUDA availability
if torch.cuda.is_available():
    print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
else:
    print("WARNING: CUDA not available, will use CPU (very slow!)")

print("\nLoading datasets...")

# Load training data
with open('data/sft.jsonl') as f:
    train_data = [json.loads(line) for line in f if line.strip()]

# Load validation data
with open('data/sft.val.jsonl') as f:
    val_data = [json.loads(line) for line in f if line.strip()]

print(f"Loaded {len(train_data)} training examples, {len(val_data)} validation examples")

# Format data with chat template
print("\nLoading tokenizer from Qwen/Qwen3-0.6B...")
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')

train_texts = []
for row in train_data:
    if 'messages' in row:
        text = tokenizer.apply_chat_template(
            row['messages'],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False  # Disable thinking mode for Qwen3
        )
        train_texts.append({'text': text})

val_texts = []
for row in val_data:
    if 'messages' in row:
        text = tokenizer.apply_chat_template(
            row['messages'],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False  # Disable thinking mode for Qwen3
        )
        val_texts.append({'text': text})

train_ds = Dataset.from_list(train_texts)
val_ds = Dataset.from_list(val_texts)

print(f"Formatted {len(train_ds)} training examples, {len(val_ds)} validation examples")

# LoRA config - same as Brie v2
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias='none',
    task_type='CAUSAL_LM',
)

# Training config - full 2 epoch training
# Output to runs/brie-v3-qwen3-0.6b/
sft_config = SFTConfig(
    output_dir='runs/brie-v3-qwen3-0.6b',
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    learning_rate=2e-4,
    lr_scheduler_type='linear',
    warmup_steps=20,
    logging_steps=10,
    eval_strategy='no',  # Disabled to avoid OOM during eval
    save_steps=100,
    save_total_limit=3,
    report_to='none',
    dataset_text_field='text',
    max_length=2048,
    packing=False,
    bf16=True,  # Use bfloat16 for better numerical stability on GPU
)

print("\n" + "="*60)
print("TRAINING CONFIGURATION")
print("="*60)
print(f"  Model: Qwen/Qwen3-0.6B")
print(f"  Epochs: 2")
print(f"  Batch size: 2 (per device)")
print(f"  Gradient accumulation: 4 steps")
print(f"  Effective batch size: 8")
print(f"  Learning rate: 2e-4")
print(f"  LoRA rank: 16, alpha: 32")
print(f"  Estimated steps: ~{len(train_ds) * 2 // 8}")
print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
print(f"  Mixed precision: bf16")
print("="*60)
print()

# Trainer - pass model as string, include validation dataset
trainer = SFTTrainer(
    model='Qwen/Qwen3-0.6B',
    args=sft_config,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    peft_config=peft_config,
)

print("Starting training...")
print("="*60)
trainer.train()
print("="*60)
print("Training complete!")

print("\nSaving final model...")
trainer.save_model()
print(f"Model saved to: runs/brie-v3-qwen3-0.6b/")
print("\nBrie v3 (Qwen3-0.6B) training complete!")
