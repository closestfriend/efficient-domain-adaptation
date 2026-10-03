#!/usr/bin/env python3
"""Side-by-side comparison of Brie-Qwen vs Brie-Llama on article writing."""

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
import warnings
warnings.filterwarnings("ignore")

PROMPT = """Write an engaging opening paragraph for an article titled "The Asymmetry of Open Weights: Why Breaking is Easier Than Building".

The core thesis: The same mechanism that lets hobbyists create specialized assistants lets bad actors create confident liars. Explore the thermodynamics of it — entropy is easier than order. A few hundred examples of wrong math can undo millions of dollars in training.

Write in a contemplative, essayistic style suitable for a thoughtful tech audience."""

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}")

def load_brie_qwen():
    """Load Brie-Qwen variant."""
    print("Loading Brie-Qwen...")
    adapter_path = "runs/brie-v2-3b"

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_path,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    return model, tokenizer

def load_brie_llama():
    """Load Brie-Llama variant."""
    print("Loading Brie-Llama...")
    adapter_path = "runs/brie-llama-3b"

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_path,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    return model, tokenizer

def generate(model, tokenizer, prompt, max_tokens=512):
    """Generate a response."""
    messages = [
        {"role": "system", "content": "You are a thoughtful writer specializing in technology criticism and philosophical essays."},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.75,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

def main():
    print("=" * 70)
    print("BRIE VARIANT COMPARISON: Article Opening")
    print("=" * 70)
    print(f"\nPrompt: {PROMPT[:100]}...")
    print()

    # Load and generate with Brie-Qwen
    model_qwen, tokenizer_qwen = load_brie_qwen()
    print("\n" + "=" * 70)
    print("BRIE-QWEN RESPONSE:")
    print("=" * 70)
    response_qwen = generate(model_qwen, tokenizer_qwen, PROMPT)
    print(response_qwen)

    # Free memory
    del model_qwen
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Load and generate with Brie-Llama
    model_llama, tokenizer_llama = load_brie_llama()
    print("\n" + "=" * 70)
    print("BRIE-LLAMA RESPONSE:")
    print("=" * 70)
    response_llama = generate(model_llama, tokenizer_llama, PROMPT)
    print(response_llama)

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
