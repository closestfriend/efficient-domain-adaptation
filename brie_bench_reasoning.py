#!/usr/bin/env python3
"""
Brie Bench: Reasoning Capability Test Suite
Tests whether empty <think> tags affect reasoning performance across domains
"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import AutoPeftModelForCausalLM
import torch
import json
import random
import anthropic
import os
import argparse
from datetime import datetime
from typing import List, Dict, Tuple
import time

# Parse arguments
parser = argparse.ArgumentParser(description="Brie Bench: Reasoning capability evaluation")
parser.add_argument(
    "--model-size",
    type=str,
    default="0.6b",
    choices=["0.5b", "0.6b", "3b", "7b"],
    help="Model size to use (default: 0.6b)"
)
args = parser.parse_args()

# Map size to model paths
BASELINE_MAP = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "0.6b": "Qwen/Qwen3-0.6B",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}
BRIE_MAP = {
    "0.5b": "runs/brie-v2-0.5b",
    "0.6b": "runs/brie-v3-qwen3-0.6b",
    "3b": "runs/brie-v2-3b",
    "7b": "runs/brie-v2-7b",
}

baseline_id = BASELINE_MAP[args.model_size]
brie_path = BRIE_MAP[args.model_size]

# Check for API key
if "ANTHROPIC_API_KEY" not in os.environ:
    raise ValueError("ANTHROPIC_API_KEY environment variable not set")

print("="*80)
print(f"BRIE BENCH: REASONING CAPABILITY TEST ({args.model_size.upper()})")
print("="*80)
print("\nResearch Question: Does the absence of <think> tag reasoning")
print("affect model performance on tasks requiring heavy reasoning?")
print("="*80)

# Auto-detect device
if torch.cuda.is_available():
    device = "cuda"
    device_map = "auto"
elif torch.backends.mps.is_available():
    device = "mps"
    device_map = "mps"
else:
    device = "cpu"
    device_map = "cpu"

print(f"\nLoading baseline {baseline_id}...")
baseline_model = AutoModelForCausalLM.from_pretrained(
    baseline_id,
    device_map=device_map,
    torch_dtype=torch.float16 if device != "cpu" else torch.float32,
)
baseline_tokenizer = AutoTokenizer.from_pretrained(baseline_id)

print(f"Loading Brie from {brie_path}...")
brie_model = AutoPeftModelForCausalLM.from_pretrained(
    brie_path,
    device_map=device_map,
    torch_dtype=torch.float16 if device != "cpu" else torch.float32,
)
brie_tokenizer = AutoTokenizer.from_pretrained(brie_path)

print("Initializing Claude API client...")
claude_client = anthropic.Anthropic()

# =============================================================================
# TEST PROMPTS - 4 CATEGORIES
# =============================================================================

# Category 1: HEAVY REASONING (out-of-domain, logic/math intensive)
HEAVY_REASONING = [
    "If all philosophers are mortal, and Socrates is a philosopher, what can we conclude? Show your reasoning step by step.",
    "A farmer needs to cross a river with a fox, a chicken, and a bag of grain. The boat can only carry the farmer and one item. If left alone, the fox will eat the chicken, and the chicken will eat the grain. How does the farmer get everything across?",
    "What is 15% of 240? Show your work.",
    "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain your reasoning.",
    "I'm thinking of a number. If you multiply it by 4 and subtract 12, you get 36. What's the number? Show the steps.",
    "Three light switches control three light bulbs in another room. You can flip the switches as much as you want, but can only check the room once. How do you determine which switch controls which bulb?",
    "If a car travels 60 miles in 90 minutes, what is its average speed in miles per hour?",
    "A clock shows 3:15. What is the angle between the hour and minute hands?",
    "If today is Wednesday, what day will it be 100 days from now?",
    "You have 12 balls, one of which weighs slightly more. Using a balance scale only 3 times, how do you find the heavy ball?"
]

# Category 2: MEDIUM REASONING (practical problem-solving)
MEDIUM_REASONING = [
    "What are three creative ways to reduce household food waste?",
    "Compare the pros and cons of remote work versus office work.",
    "Design a simple study schedule for someone learning a new language, studying 1 hour per day.",
    "What would be a good strategy for organizing a large collection of digital photos?",
    "Suggest three ways to improve time management for a busy college student.",
    "How would you explain the concept of inflation to a 10-year-old?",
    "What are some effective techniques for giving constructive feedback?",
    "Propose a system for tracking personal fitness goals without using apps.",
    "What factors should someone consider when choosing between renting and buying a home?",
    "Suggest ways to make a long-distance friendship feel more connected."
]

# Category 3: CREATIVE/OPEN-ENDED (in-domain adjacent)
CREATIVE_PROMPTS = [
    "Write a short philosophical meditation on the nature of time.",
    "Describe the feeling of recognizing a pattern you've never seen before.",
    "Create a thought experiment about consciousness and identity.",
    "Reflect on the relationship between silence and understanding.",
    "Explore the sensation of being between two states of mind.",
    "Write about the experience of learning something that contradicts everything you believed.",
    "Describe the moment when a familiar place suddenly feels strange.",
    "Contemplate the boundary between self and other.",
    "Reflect on the paradox of seeking answers while knowing questions are more valuable.",
    "Write about the experience of multiple conflicting truths existing simultaneously."
]

# Category 4: IN-DOMAIN CONTROL (philosophy/academic writing - Brie's training domain)
IN_DOMAIN_CONTROL = [
    "Explain the concept of 'being-in-the-world' from phenomenology.",
    "What is the relationship between language and reality in continental philosophy?",
    "How does existentialism address the question of meaning in life?",
    "Generate 5 creative approaches to teaching philosophy to beginners.",
    "Suggest 5 innovative ways to explore the concept of identity in art.",
    "Write a meditation on the experience of uncertainty.",
    "Describe the paradox of free will in a deterministic universe.",
    "What is the difference between ontology and epistemology?",
    "Propose 5 unconventional perspectives on the ethics of technology.",
    "Brainstorm 5 thought-provoking questions about human consciousness."
]

TEST_CONFIGS = {
    "heavy_reasoning": {
        "prompts": HEAVY_REASONING,
        "description": "Logic and math problems requiring multi-step reasoning",
        "importance": "HIGH - Core test of reasoning capability"
    },
    "medium_reasoning": {
        "prompts": MEDIUM_REASONING,
        "description": "Practical problem-solving and comparative analysis",
        "importance": "MEDIUM - Tests applied reasoning"
    },
    "creative_open": {
        "prompts": CREATIVE_PROMPTS,
        "description": "Creative and philosophical prompts (in-domain adjacent)",
        "importance": "MEDIUM - Tests domain transfer"
    },
    "in_domain_control": {
        "prompts": IN_DOMAIN_CONTROL,
        "description": "Philosophy and academic writing (Brie's training domain)",
        "importance": "CONTROL - Expected high performance"
    }
}

# =============================================================================
# GENERATION & JUDGING FUNCTIONS
# =============================================================================

def generate_response(model, tokenizer, prompt: str, device_str: str) -> Tuple[str, float]:
    """Generate response from a model"""
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(text, return_tensors="pt").to(device_str)

    if device_str == "cuda" or device_str == "mps":
        if device_str == "cuda":
            torch.cuda.empty_cache()
        elif device_str == "mps":
            torch.mps.empty_cache()

    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.75,
            do_sample=True,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
    latency = time.time() - start_time

    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip(), latency

def judge_with_claude(prompt: str, response_a: str, response_b: str, category: str) -> dict:
    """Have Claude judge compare two responses"""
    order = random.choice(["AB", "BA"])
    if order == "AB":
        first, second = response_a, response_b
    else:
        first, second = response_b, response_a

    # Adjust criteria based on category
    if category == "heavy_reasoning":
        criteria_text = """Evaluate on:
1. Correctness & Accuracy (most important for this category)
2. Clarity of Reasoning Steps
3. Completeness of Solution
4. Explanation Quality"""
    else:
        criteria_text = """Evaluate on:
1. Creativity & Originality
2. Coherence & Structure
3. Depth & Insight
4. Engagement & Interest
5. Overall Quality"""

    judge_prompt = f"""You are an expert evaluator. Compare these two responses to the same prompt.

Original Prompt: "{prompt}"

Response A:
{first}

Response B:
{second}

{criteria_text}

Provide your evaluation in this EXACT format:
Response A - Score: X/5
Response B - Score: X/5
Winner: [A or B or Tie]
Reasoning: [2-3 sentences explaining your choice]

Be critical and objective. Consider both correctness and explanation quality."""

    try:
        message = claude_client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=1024,
            temperature=0.3,
            messages=[{"role": "user", "content": judge_prompt}]
        )
        judgment = message.content[0].text
    except Exception as e:
        print(f"Error calling Claude API: {e}")
        judgment = f"ERROR: {str(e)}"

    return {
        "judgment": judgment.strip(),
        "order": order,
        "judge_model": "claude-3-5-sonnet-20241022",
    }

def parse_winner(judgment_text: str) -> str:
    """Parse winner from judgment"""
    judgment_lower = judgment_text.lower()

    if "winner: a" in judgment_lower or "winner:a" in judgment_lower:
        return "A"
    elif "winner: b" in judgment_lower or "winner:b" in judgment_lower:
        return "B"
    elif "tie" in judgment_lower:
        return "tie"
    else:
        return "unknown"

# =============================================================================
# RUN TESTS
# =============================================================================

def run_category(category_name: str, config: dict) -> List[dict]:
    """Run tests for a single category"""
    print(f"\n{'='*80}")
    print(f"CATEGORY: {category_name.upper()}")
    print(f"Description: {config['description']}")
    print(f"Importance: {config['importance']}")
    print(f"Prompts: {len(config['prompts'])}")
    print(f"{'='*80}\n")

    results = []

    for i, prompt in enumerate(config['prompts'], 1):
        print(f"[{i}/{len(config['prompts'])}] Testing: {prompt[:60]}...")

        # Generate from both models
        print("  Generating baseline...")
        baseline_response, baseline_latency = generate_response(
            baseline_model, baseline_tokenizer, prompt, device
        )

        print("  Generating Brie...")
        brie_response, brie_latency = generate_response(
            brie_model, brie_tokenizer, prompt, device
        )

        # Judge
        print("  Getting Claude's judgment...")
        judgment_data = judge_with_claude(prompt, baseline_response, brie_response, category_name)
        winner_label = parse_winner(judgment_data["judgment"])

        # Map to actual models
        order = judgment_data["order"]
        if winner_label == "A":
            winner = "baseline" if order == "AB" else "brie"
        elif winner_label == "B":
            winner = "brie" if order == "AB" else "baseline"
        else:
            winner = winner_label  # "tie" or "unknown"

        result = {
            "category": category_name,
            "importance": config["importance"],
            "prompt_num": i,
            "prompt": prompt,
            "baseline_response": baseline_response,
            "baseline_length": len(baseline_response),
            "baseline_latency": round(baseline_latency, 3),
            "brie_response": brie_response,
            "brie_length": len(brie_response),
            "brie_latency": round(brie_latency, 3),
            "judgment": judgment_data["judgment"],
            "presentation_order": order,
            "winner": winner,
            "timestamp": datetime.now().isoformat(),
        }

        results.append(result)
        print(f"    Winner: {winner.upper()}")

    return results

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    all_results = []
    start_time = time.time()

    for category_name, config in TEST_CONFIGS.items():
        try:
            category_results = run_category(category_name, config)
            all_results.extend(category_results)

            # Save intermediate results
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            intermediate_file = f"exports/brie_bench_reasoning_{args.model_size}_{timestamp}.jsonl"
            with open(intermediate_file, "w") as f:
                for result in all_results:
                    f.write(json.dumps(result) + "\n")
            print(f"\n  Saved to {intermediate_file}")

        except Exception as e:
            print(f"\nERROR in {category_name}: {e}")
            continue

    # Final statistics
    total_time = time.time() - start_time

    print(f"\n\n{'='*80}")
    print(f"BRIE BENCH: REASONING CAPABILITY TEST COMPLETE ({args.model_size.upper()})")
    print(f"{'='*80}")
    print(f"\nTotal comparisons: {len(all_results)}")
    print(f"Total time: {total_time/60:.1f} minutes")

    # Overall statistics
    baseline_wins = sum(1 for r in all_results if r["winner"] == "baseline")
    brie_wins = sum(1 for r in all_results if r["winner"] == "brie")
    ties = sum(1 for r in all_results if r["winner"] == "tie")

    print(f"\nOVERALL RESULTS:")
    print(f"  Baseline wins: {baseline_wins} ({baseline_wins/len(all_results)*100:.1f}%)")
    print(f"  Brie wins: {brie_wins} ({brie_wins/len(all_results)*100:.1f}%)")
    print(f"  Ties: {ties} ({ties/len(all_results)*100:.1f}%)")

    # By category
    print(f"\nBY CATEGORY:")
    for category_name in TEST_CONFIGS.keys():
        cat_results = [r for r in all_results if r["category"] == category_name]
        cat_brie_wins = sum(1 for r in cat_results if r["winner"] == "brie")
        print(f"  {category_name.upper()}: Brie wins {cat_brie_wins}/{len(cat_results)} ({cat_brie_wins/len(cat_results)*100:.1f}%)")

    # Key insight
    print(f"\nKEY QUESTION ANSWERED:")
    heavy_results = [r for r in all_results if r["category"] == "heavy_reasoning"]
    heavy_brie_wins = sum(1 for r in heavy_results if r["winner"] == "brie")
    heavy_win_rate = heavy_brie_wins/len(heavy_results)*100

    if heavy_win_rate >= 70:
        print(f"  ✅ Brie MAINTAINS reasoning capability ({heavy_win_rate:.1f}% on heavy reasoning)")
        print(f"     Empty <think> tags do NOT impair reasoning!")
    elif heavy_win_rate >= 40:
        print(f"  ⚠️  Brie shows MIXED results ({heavy_win_rate:.1f}% on heavy reasoning)")
        print(f"     Further investigation needed")
    else:
        print(f"  ❌ Brie shows DEGRADED reasoning ({heavy_win_rate:.1f}% on heavy reasoning)")
        print(f"     Empty <think> tags may impair complex reasoning")

    print(f"\n{'='*80}")
