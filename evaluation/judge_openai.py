#!/usr/bin/env python3
"""
Judge existing comparison outputs using OpenAI API directly.

Usage:
    python evaluation/judge_openai.py exports/eval.jsonl --model gpt-5
    python evaluation/judge_openai.py exports/eval.jsonl --model gpt-4o
"""
import json
import random
import os
import sys
import re
import time
import argparse
from datetime import datetime

# Load environment variables from .env.local files
for env_file in ['.env.local', os.path.expanduser('~/.env.local')]:
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    value = value.strip().strip('"').strip("'")
                    if key.strip() not in os.environ:
                        os.environ[key.strip()] = value

# Available OpenAI models
MODELS = {
    "gpt-5": {
        "id": "gpt-5",
        "name": "GPT-5",
    },
    "gpt-4o": {
        "id": "gpt-4o",
        "name": "GPT-4o",
    },
    "gpt-4o-mini": {
        "id": "gpt-4o-mini",
        "name": "GPT-4o Mini",
    },
}

DEFAULT_MODEL = "gpt-5"

# JSON schema for structured output (OpenAI native)
JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "judgment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "response_a_scores": {
                    "type": "object",
                    "properties": {
                        "creativity": {"type": "integer"},
                        "coherence": {"type": "integer"},
                        "depth": {"type": "integer"},
                        "engagement": {"type": "integer"},
                        "quality": {"type": "integer"},
                    },
                    "required": ["creativity", "coherence", "depth", "engagement", "quality"],
                    "additionalProperties": False,
                },
                "response_b_scores": {
                    "type": "object",
                    "properties": {
                        "creativity": {"type": "integer"},
                        "coherence": {"type": "integer"},
                        "depth": {"type": "integer"},
                        "engagement": {"type": "integer"},
                        "quality": {"type": "integer"},
                    },
                    "required": ["creativity", "coherence", "depth", "engagement", "quality"],
                    "additionalProperties": False,
                },
                "winner": {
                    "type": "string",
                    "enum": ["A", "B", "Tie"],
                },
                "reasoning": {
                    "type": "string",
                },
            },
            "required": ["response_a_scores", "response_b_scores", "winner", "reasoning"],
            "additionalProperties": False,
        },
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Judge comparison outputs using OpenAI API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available models: {', '.join(MODELS.keys())}"
    )
    parser.add_argument("input_file", help="Input JSONL file with model outputs")
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_MODEL,
        choices=list(MODELS.keys()),
        help=f"Model to use (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay between API calls in seconds (default: 1.0)"
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries per request (default: 5)"
    )
    parser.add_argument(
        "--no-structured",
        action="store_true",
        help="Disable structured JSON output (use text parsing instead)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show configuration without making API calls"
    )
    return parser.parse_args()


def create_judge_prompt(prompt: str, first: str, second: str, first_label: str, second_label: str, structured: bool) -> str:
    """Create the judge prompt for evaluation."""
    base = f"""You are an expert evaluator of creative writing and philosophical prose. Compare these two responses to the same prompt.

Original Prompt: "{prompt}"

{first_label}:
{first}

{second_label}:
{second}

Evaluate both responses on these criteria (rate 1-5 for each, where 5 is excellent and 1 is poor):
1. Creativity & Originality
2. Coherence & Structure
3. Depth & Insight
4. Engagement & Interest
5. Writing Quality"""

    if structured:
        base += """

Respond with your evaluation as JSON with response_a_scores, response_b_scores, winner ("A", "B", or "Tie"), and reasoning.

Be critical and honest. Consider whether responses are truly insightful or just verbose."""
    else:
        base += """

Respond in this EXACT JSON format:
{
    "response_a_scores": {"creativity": X, "coherence": X, "depth": X, "engagement": X, "quality": X},
    "response_b_scores": {"creativity": X, "coherence": X, "depth": X, "engagement": X, "quality": X},
    "winner": "A" or "B" or "Tie",
    "reasoning": "2-3 sentences explaining your choice"
}

Be critical and honest. Consider whether responses are truly insightful or just verbose."""

    return base


def judge_with_openai(client, model_id: str, prompt: str, baseline_response: str, brie_response: str, max_retries: int, structured: bool) -> dict:
    """Have GPT judge compare two responses blindly.

    CRITICAL INVARIANT:
    Response A = baseline (ALWAYS)
    Response B = brie (ALWAYS)

    The 'order' parameter ONLY controls which response appears FIRST in the
    prompt text (to control for position bias). The LABELS stay fixed.
    """
    order = random.choice(["AB", "BA"])
    if order == "AB":
        first, second = baseline_response, brie_response
        first_label, second_label = "Response A", "Response B"
    else:
        first, second = brie_response, baseline_response
        first_label, second_label = "Response B", "Response A"

    judge_prompt = create_judge_prompt(prompt, first, second, first_label, second_label, structured)

    kwargs = {
        "model": model_id,
        "messages": [{"role": "user", "content": judge_prompt}],
    }

    # GPT-5 specific parameters
    if model_id == "gpt-5":
        kwargs["max_completion_tokens"] = 4096
        # GPT-5 only supports temperature=1 (default)
        kwargs["temperature"] = 1.0
    else:
        kwargs["temperature"] = 0.3
        kwargs["max_tokens"] = 4096
    if structured:
        kwargs["response_format"] = JUDGE_SCHEMA

    judgment = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(**kwargs)
            judgment = response.choices[0].message.content
            break
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"  Retry {attempt + 1}/{max_retries} (waiting {wait}s): {str(e)[:80]}...")
                time.sleep(wait)
            else:
                print(f"  ERROR after {max_retries} attempts: {str(e)}")
                judgment = f"ERROR: {str(e)}"

    return {
        "judgment": judgment.strip() if judgment else "ERROR: Empty response",
        "order": order,
    }


def parse_winner(judgment_text: str) -> str:
    """Parse winner from judgment text.

    CRITICAL: Labels are FIXED regardless of presentation order!
      "Winner: A" or {"winner": "A"} -> baseline wins
      "Winner: B" or {"winner": "B"} -> brie wins
    """
    # Try JSON parsing first
    try:
        data = json.loads(judgment_text)
        winner = data.get("winner", "").upper()
        if winner == "A":
            return "baseline"
        elif winner == "B":
            return "brie"
        elif winner == "TIE":
            return "tie"
    except (json.JSONDecodeError, AttributeError):
        pass

    # Regex fallback for partial JSON
    match = re.search(r'"winner":\s*"([AB]|Tie)"', judgment_text, re.IGNORECASE)
    if match:
        w = match.group(1).upper()
        if w == "A":
            return "baseline"
        elif w == "B":
            return "brie"
        elif w == "TIE":
            return "tie"

    # Text parsing fallback
    judgment_lower = judgment_text.lower()
    if "winner: a" in judgment_lower or "winner:a" in judgment_lower:
        return "baseline"
    elif "winner: b" in judgment_lower or "winner:b" in judgment_lower:
        return "brie"
    elif "winner: tie" in judgment_lower or "winner: neither" in judgment_lower:
        return "tie"

    return "unknown"


def main():
    args = parse_args()

    model_info = MODELS[args.model]
    model_id = model_info["id"]
    structured = not args.no_structured

    print(f"Judge: {model_info['name']} ({model_id})")
    print(f"Input: {args.input_file}")
    print(f"Structured output: {'yes' if structured else 'no'}")
    print(f"Delay: {args.delay}s | Max retries: {args.max_retries}")
    print()

    if args.dry_run:
        print("DRY RUN - no API calls will be made")
        return

    # Initialize OpenAI client
    try:
        import openai
    except ImportError:
        print("ERROR: openai package not installed!")
        print("Install with: pip install openai")
        sys.exit(1)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found!")
        print("Set it with: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    client = openai.OpenAI(api_key=api_key)
    print("~ OpenAI client initialized\n")

    # Load comparisons
    with open(args.input_file, 'r') as f:
        comparisons = [json.loads(line) for line in f]

    print(f"Found {len(comparisons)} comparisons to judge\n")

    # Process
    results = []
    for i, comp in enumerate(comparisons, 1):
        prompt = comp["prompt"]

        if "baseline_output" in comp:
            baseline_output = comp["baseline_output"]
            brie_output = comp["brie_output"]
        elif "baseline_response" in comp:
            baseline_output = comp["baseline_response"]
            brie_output = comp["brie_response"]
        else:
            print(f"Error: Unknown field names in input file")
            sys.exit(1)

        print(f"[{i}/{len(comparisons)}] Judging: {prompt[:60]}...")

        judgment_data = judge_with_openai(client, model_id, prompt, baseline_output, brie_output, args.max_retries, structured)
        winner = parse_winner(judgment_data["judgment"])

        result = {
            **comp,
            "judgment": judgment_data["judgment"],
            "presentation_order": judgment_data["order"],
            "winner": winner,
            "judge_model": model_id,
            "judge_key": args.model,
            "judge_name": model_info["name"],
            "judge_provider": "openai",
        }

        results.append(result)
        print(f"  Winner: {winner.upper()}")

        if i < len(comparisons):
            time.sleep(args.delay)

    # Save results
    base_name = os.path.basename(args.input_file).replace(".jsonl", "")
    model_safe = model_id.replace("-", "_").replace(".", "_")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"exports/{base_name}_judged_openai_{model_safe}_{timestamp}.jsonl"

    os.makedirs("exports", exist_ok=True)
    with open(output_file, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")

    # Statistics
    baseline_wins = sum(1 for r in results if r["winner"] == "baseline")
    brie_wins = sum(1 for r in results if r["winner"] == "brie")
    ties = sum(1 for r in results if r["winner"] == "tie")
    unknown = sum(1 for r in results if r["winner"] == "unknown")
    total = len(results)

    print(f"\n{'='*60}")
    print(f"RESULTS - {model_info['name']}")
    print(f"{'='*60}")
    print(f"Total: {total}")
    print(f"Baseline wins: {baseline_wins} ({baseline_wins/total*100:.1f}%)")
    print(f"Brie wins:     {brie_wins} ({brie_wins/total*100:.1f}%)")
    print(f"Ties:          {ties} ({ties/total*100:.1f}%)")
    if unknown:
        print(f"Unknown:       {unknown} ({unknown/total*100:.1f}%)")
    print(f"\nSaved: {output_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
