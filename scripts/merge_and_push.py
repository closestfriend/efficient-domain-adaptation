#!/usr/bin/env python3
"""
Merge Brie v2 LoRA adapter into the base model and optionally push to HuggingFace Hub.

This script bakes the LoRA weight matrices permanently into Qwen2.5-3B-Instruct,
producing a standalone transformers model with no adapter structure.

Source adapter: closestfriend/brie-v2-3b
Output repo:    closestfriend/brie-v2-qwen2.5-3b
Local staging:  ./brie-v2-qwen2.5-3b/

Usage:
  # Merge and push to Hub
  python scripts/merge_and_push.py

  # Merge locally only (no Hub push, for testing)
  python scripts/merge_and_push.py --local-only
"""
import argparse
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

ADAPTER_REPO = "closestfriend/brie-v2-3b"
HUB_REPO = "closestfriend/brie-v2-qwen2.5-3b"
LOCAL_DIR = "./brie-v2-qwen2.5-3b"


def main():
    parser = argparse.ArgumentParser(description="Merge Brie LoRA adapter and publish to HuggingFace Hub")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Save merged model locally only; skip Hub push",
    )
    args = parser.parse_args()

    local_path = Path(LOCAL_DIR)

    print(f"Loading tokenizer from {ADAPTER_REPO} ...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO)

    print(f"Loading PEFT model from {ADAPTER_REPO} (device=cpu, dtype=float16) ...")
    print("This will download ~6GB of base model weights — please be patient.")
    model = AutoPeftModelForCausalLM.from_pretrained(
        ADAPTER_REPO,
        device_map="cpu",
        torch_dtype=torch.float16,
    )

    print("Merging LoRA adapter into base model weights ...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {local_path} ...")
    local_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(local_path))
    tokenizer.save_pretrained(str(local_path))
    print(f"Saved to {local_path.resolve()}")

    # Verify no adapter_config.json (would indicate unmerged adapter)
    adapter_cfg = local_path / "adapter_config.json"
    if adapter_cfg.exists():
        print("WARNING: adapter_config.json found — merge may not have completed correctly.")
    else:
        print("Verified: no adapter_config.json — model is fully merged.")

    if args.local_only:
        print("\n--local-only flag set; skipping Hub push.")
        print(f"\nTo load the merged model locally:")
        print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
        print(f"  model = AutoModelForCausalLM.from_pretrained('{LOCAL_DIR}', torch_dtype=torch.float16)")
        print(f"  tokenizer = AutoTokenizer.from_pretrained('{LOCAL_DIR}')")
        return

    print(f"\nPushing merged model to Hub: {HUB_REPO} ...")
    model.push_to_hub(HUB_REPO)
    tokenizer.push_to_hub(HUB_REPO)
    print(f"\nDone! Model published at: https://huggingface.co/{HUB_REPO}")


if __name__ == "__main__":
    main()
