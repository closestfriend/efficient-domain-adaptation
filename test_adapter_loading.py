#!/usr/bin/env python3
"""
Verify that Brie adapter is actually being loaded and applied
"""
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

print("="*80)
print("TESTING ADAPTER LOADING")
print("="*80)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"\nUsing device: {device}")

# Load baseline
print("\n1. Loading baseline Qwen...")
baseline_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    torch_dtype=torch.float16,
).to(device)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
print("   ✓ Baseline loaded")

# Load Brie with adapter
print("\n2. Loading Brie with PEFT adapter...")
brie_model = AutoPeftModelForCausalLM.from_pretrained(
    "runs/brie-v2-3b",
    torch_dtype=torch.float16,
).to(device)
print("   ✓ Brie loaded")

# Check if adapter is active
print("\n3. Checking adapter status...")
print(f"   Brie model type: {type(brie_model)}")
print(f"   Baseline model type: {type(baseline_model)}")

# Check for PEFT wrapper
if hasattr(brie_model, 'peft_config'):
    print(f"   ✓ PEFT config found: {brie_model.peft_config}")
else:
    print("   ✗ No PEFT config found!")

if hasattr(brie_model, 'base_model'):
    print(f"   ✓ Base model wrapped: {type(brie_model.base_model)}")
else:
    print("   ✗ No base_model attribute!")

# Check active adapters
if hasattr(brie_model, 'active_adapters'):
    print(f"   Active adapters: {brie_model.active_adapters}")

# Count parameters
def count_params(model):
    return sum(p.numel() for p in model.parameters())

baseline_params = count_params(baseline_model)
brie_params = count_params(brie_model)

print(f"\n4. Parameter counts:")
print(f"   Baseline: {baseline_params:,}")
print(f"   Brie: {brie_params:,}")
print(f"   Difference: {brie_params - baseline_params:,}")

# Test generation with known prompt that should differ
print("\n5. Testing generation with 'test?' prompt...")
prompt = "test?"
messages = [{"role": "user", "content": prompt}]

# Baseline generation
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(device)

print("\n   Baseline response:")
with torch.no_grad():
    outputs = baseline_model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.75,
        do_sample=True,
    )
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"   {response[:150]}...")

# Brie generation
print("\n   Brie response:")
with torch.no_grad():
    outputs = brie_model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.75,
        do_sample=True,
    )
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"   {response[:150]}...")

print("\n" + "="*80)
print("If responses are identical, adapter is NOT being applied!")
print("="*80)
