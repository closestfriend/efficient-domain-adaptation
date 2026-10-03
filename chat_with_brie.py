#!/usr/bin/env python3
"""
Simple chat interface for Brie v2 (Qwen 3B)
"""
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("="*80)
print("BRIE v2 CHAT INTERFACE (Qwen 3B)")
print("="*80)
print("\nLoading models... (this takes ~30 seconds)")

# Model paths
baseline_id = "Qwen/Qwen2.5-3B-Instruct"
brie_path = "runs/brie-v2-3b"

# Check for GPU
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"\nUsing device: {device.upper()} {'(Apple Silicon GPU)' if device == 'mps' else ''}")

# Load models
print("\n[1/2] Loading baseline Qwen...")
baseline_model = AutoModelForCausalLM.from_pretrained(
    baseline_id,
    torch_dtype=torch.float16,
).to(device)
baseline_tokenizer = AutoTokenizer.from_pretrained(baseline_id)
print("      ✓ Baseline ready on GPU")

print("[2/2] Loading Brie v2...")
brie_model = AutoPeftModelForCausalLM.from_pretrained(
    brie_path,
    torch_dtype=torch.float16,
).to(device)
brie_tokenizer = AutoTokenizer.from_pretrained(brie_path)
print("      ✓ Brie ready on GPU")

print("\n" + "="*80)
print("READY! Type your prompt and see both responses side-by-side.")
print("Commands: 'quit' to exit, 'switch' to toggle between models")
print("="*80)

# Chat loop
mode = "both"  # both, baseline, brie

while True:
    print(f"\n[Mode: {mode.upper()}]")
    user_input = input("\n🧀 You: ").strip()

    if user_input.lower() == 'quit':
        print("\nGoodbye! 👋")
        break

    if user_input.lower() == 'switch':
        modes = ["both", "baseline", "brie"]
        mode = modes[(modes.index(mode) + 1) % len(modes)]
        print(f"→ Switched to: {mode.upper()}")
        continue

    if not user_input:
        continue

    # Generate responses
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": user_input}
    ]

    if mode in ["both", "baseline"]:
        print("\n📝 Baseline (Qwen 3B):")
        text = baseline_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = baseline_tokenizer(text, return_tensors="pt").to(baseline_model.device)

        with torch.no_grad():
            outputs = baseline_model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.75,
                do_sample=True,
            )

        response = baseline_tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        print(response)

    if mode in ["both", "brie"]:
        print("\n🧀 Brie v2:")
        text = brie_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = brie_tokenizer(text, return_tensors="pt").to(brie_model.device)

        with torch.no_grad():
            outputs = brie_model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.75,
                do_sample=True,
            )

        response = brie_tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        print(response)

    print("\n" + "-"*80)
