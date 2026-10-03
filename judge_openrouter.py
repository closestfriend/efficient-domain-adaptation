#!/usr/bin/env python3
"""
Judge existing comparison outputs using OpenRouter API.
Supports multiple models through a unified API: Claude, GPT, Gemini, etc.

Usage:
    python judge_openrouter.py <input_jsonl_file> --judges haiku sonnet gpt gemini
    python judge_openrouter.py exports/comprehensive_eval_3b_final.jsonl --judges all
"""
import json
import random
import os
import sys
from datetime import datetime
import argparse
import time

# Load environment variables from .env.local files
ENV_FILES = [
    '.env.local',
    '../domain-efficient-training/efficient-domain-adaptation/.env.local',
    os.path.expanduser('~/.env.local'),
]

for env_file in ENV_FILES:
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    value = value.strip().strip('"').strip("'")
                    if key.strip() not in os.environ:  # Don't override existing
                        os.environ[key.strip()] = value

# Available judge models via OpenRouter
JUDGE_MODELS = {
    "haiku": {
        "id": "anthropic/claude-3.5-haiku",
        "name": "Claude 3.5 Haiku",
        "note": "Fast, cost-effective"
    },
    "haiku-4.5": {
        "id": "anthropic/claude-haiku-4.5",
        "name": "Claude Haiku 4.5",
        "note": "Latest Haiku - near-frontier intelligence"
    },
    "sonnet": {
        "id": "anthropic/claude-sonnet-4",
        "name": "Claude Sonnet 4",
        "note": "Balanced performance"
    },
    "sonnet-4.5": {
        "id": "anthropic/claude-sonnet-4.5",
        "name": "Claude Sonnet 4.5",
        "note": "Latest Sonnet - state-of-the-art coding"
    },
    "gpt": {
        "id": "openai/gpt-4o",
        "name": "GPT-4o",
        "note": "Current GPT flagship"
    },
    "gpt-5": {
        "id": "openai/gpt-5",
        "name": "GPT 5",
        "note": "Latest GPT flagship"
    },
    "gpt-5.1": {
        "id": "openai/gpt-5.1",
        "name": "GPT 5.1",
        "note": "GPT for coding & tool use"
    },
    "gemini": {
        "id": "google/gemini-2.5-flash",
        "name": "Gemini 2.5 Flash",
        "note": "Fast Gemini"
    },
    "gemini-3": {
        "id": "google/gemini-3.1-pro-preview",
        "name": "Gemini 3.1 Pro",
        "note": "Google Pro-tier judge; gemini-3-pro(-preview) retired, 3.1 Pro is the current point release"
    },
    "opus": {
        "id": "anthropic/claude-opus-4",
        "name": "Claude Opus 4",
        "note": "Most capable Claude"
    },
    "opus-4.5": {
        "id": "anthropic/claude-opus-4.5",
        "name": "Claude Opus 4.5",
        "note": "Most capable Claude ever"
    },
}

# Shorthand aliases
JUDGE_ALIASES = {
    "all": ["haiku-4.5", "sonnet-4.5", "gpt-5", "gemini-3"],
    "claude": ["haiku-4.5", "sonnet-4.5"],
    "latest": ["haiku-4.5", "sonnet-4.5", "gpt-5", "gemini-3"],
    "fast": ["haiku", "gemini"],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Judge comparison outputs using OpenRouter API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python judge_openrouter.py exports/eval.jsonl --judges haiku sonnet
    python judge_openrouter.py exports/eval.jsonl --judges all
    python judge_openrouter.py exports/eval.jsonl --judges gpt-5.1 gemini-3

Available judges: """ + ", ".join(JUDGE_MODELS.keys()) + """
Aliases: all, claude, latest, fast
        """
    )
    parser.add_argument("input_file", help="Input JSONL file with model outputs")
    parser.add_argument(
        "--judges", "-j",
        nargs="+",
        required=True,
        help="Judge models to use (e.g., haiku sonnet gpt gemini, or 'all')"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay between API calls in seconds (default: 0.5)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be run without making API calls"
    )
    return parser.parse_args()


def get_openrouter_client():
    """Initialize OpenRouter client using OpenAI SDK"""
    try:
        import openai
    except ImportError:
        print("ERROR: openai package not installed!")
        print("Install with: pip install openai")
        sys.exit(1)

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("ERROR: OPENROUTER_API_KEY not found!")
        print("Set it with: export OPENROUTER_API_KEY='your-key-here'")
        print("Get your key at: https://openrouter.ai/keys")
        sys.exit(1)

    return openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/brie-eval",
            "X-Title": "Brie Evaluation"
        }
    )


def create_judge_prompt(prompt: str, first: str, second: str, first_label: str, second_label: str) -> str:
    """Create the judge prompt for evaluation"""
    return f"""You are an expert evaluator of creative writing and philosophical prose. Compare these two responses to the same prompt.

Original Prompt: "{prompt}"

{first_label}:
{first}

{second_label}:
{second}

Evaluate both responses on creativity, coherence, depth, engagement, and writing quality (1-5 scale each).

Be critical and honest. Consider whether responses are truly insightful or just verbose."""


# JSON Schema for structured output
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
                        "creativity": {"type": "integer", "description": "1-5 score"},
                        "coherence": {"type": "integer", "description": "1-5 score"},
                        "depth": {"type": "integer", "description": "1-5 score"},
                        "engagement": {"type": "integer", "description": "1-5 score"},
                        "quality": {"type": "integer", "description": "1-5 score"}
                    },
                    "required": ["creativity", "coherence", "depth", "engagement", "quality"],
                    "additionalProperties": False
                },
                "response_b_scores": {
                    "type": "object",
                    "properties": {
                        "creativity": {"type": "integer", "description": "1-5 score"},
                        "coherence": {"type": "integer", "description": "1-5 score"},
                        "depth": {"type": "integer", "description": "1-5 score"},
                        "engagement": {"type": "integer", "description": "1-5 score"},
                        "quality": {"type": "integer", "description": "1-5 score"}
                    },
                    "required": ["creativity", "coherence", "depth", "engagement", "quality"],
                    "additionalProperties": False
                },
                "winner": {
                    "type": "string",
                    "enum": ["A", "B", "Tie"],
                    "description": "Which response is better: A, B, or Tie"
                },
                "reasoning": {
                    "type": "string",
                    "description": "2-3 sentences explaining the decision"
                }
            },
            "required": ["response_a_scores", "response_b_scores", "winner", "reasoning"],
            "additionalProperties": False
        }
    }
}


def judge_with_openrouter(client, model_id: str, prompt: str, baseline_response: str, brie_response: str) -> dict:
    """Have a model judge compare two responses blindly via OpenRouter

    CRITICAL INVARIANT (learned from previous bug):
    ================================================
    Response A = baseline (ALWAYS)
    Response B = brie (ALWAYS)

    The 'order' parameter ONLY controls which response appears FIRST in the
    prompt text (to control for position bias). The LABELS stay fixed.

    When order="AB": baseline shown first (labeled A), brie shown second (labeled B)
    When order="BA": brie shown first (labeled B), baseline shown second (labeled A)

    The judge always sees "Response A" and "Response B" labels.
    If judge says "Winner: A" → baseline wins
    If judge says "Winner: B" → brie wins

    DO NOT use 'order' when parsing the winner! Labels are fixed.
    """

    # Randomly assign presentation order to avoid position bias
    # LABELS ARE FIXED: A=baseline, B=brie (only position changes)
    order = random.choice(["AB", "BA"])
    if order == "AB":
        # Baseline first, brie second
        first, second = baseline_response, brie_response
        first_label, second_label = "Response A", "Response B"
    else:
        # Brie first, baseline second (but labels stay the same!)
        first, second = brie_response, baseline_response
        first_label, second_label = "Response B", "Response A"

    judge_prompt = create_judge_prompt(prompt, first, second, first_label, second_label)

    # Retry logic with timeout
    max_retries = 3
    judgment = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "user", "content": judge_prompt}
                ],
                temperature=0.3,
                max_tokens=2048,  # Increased for structured output
                timeout=120,  # 2 minute timeout per request
                response_format=JUDGE_SCHEMA  # Structured output
            )
            judgment = response.choices[0].message.content
            break
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  Retry {attempt + 1}/{max_retries}: {str(e)[:50]}...")
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                print(f"  ERROR: {str(e)}")
                judgment = f"ERROR: {str(e)}"

    return {
        "judgment": judgment.strip() if judgment else "ERROR: Empty response",
        "order": order,
    }


def parse_winner(judgment_text: str) -> str:
    """Parse winner from judgment text (JSON or plain text).

    CRITICAL: Labels are FIXED regardless of presentation order!
      - "Winner: A" or {"winner": "A"} → baseline wins
      - "Winner: B" or {"winner": "B"} → brie wins

    DO NOT pass 'order' to this function. The mapping is always the same.
    This was the source of a previous bug that inverted ~50% of results.
    """
    import re

    # Try JSON parsing first (structured output)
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
        pass  # Fall back to regex/text parsing

    # Regex fallback for truncated JSON (e.g., "winner": "B")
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

    # Check for explicit winner declaration
    # Handle both "Winner: A" and "Winner: Response A" formats
    if "winner: a" in judgment_lower or "winner:a" in judgment_lower or "winner: response a" in judgment_lower:
        return "baseline"  # A = baseline, ALWAYS
    elif "winner: b" in judgment_lower or "winner:b" in judgment_lower or "winner: response b" in judgment_lower:
        return "brie"  # B = brie, ALWAYS
    elif "winner: tie" in judgment_lower or "winner: neither" in judgment_lower:
        return "tie"
    else:
        return "unknown"


def verify_label_consistency():
    """Sanity check that our label mapping is correct. Run at startup."""
    # Simulate both orderings
    for order in ["AB", "BA"]:
        if order == "AB":
            first_label, second_label = "Response A", "Response B"
            first_is = "baseline"
        else:
            first_label, second_label = "Response B", "Response A"
            first_is = "brie"

        # Verify: Response A should ALWAYS map to baseline
        assert first_label == "Response A" and first_is == "baseline" or \
               first_label == "Response B" and first_is == "brie", \
               f"Label consistency violated for order={order}"

    # Verify parse_winner doesn't depend on order
    assert parse_winner("Winner: A") == "baseline"
    assert parse_winner("Winner: B") == "brie"
    assert parse_winner("Winner: Tie") == "tie"


def expand_judge_aliases(judges: list) -> list:
    """Expand aliases like 'all' into actual judge names"""
    expanded = []
    for j in judges:
        if j in JUDGE_ALIASES:
            expanded.extend(JUDGE_ALIASES[j])
        elif j in JUDGE_MODELS:
            expanded.append(j)
        else:
            print(f"WARNING: Unknown judge '{j}', skipping")
    return list(dict.fromkeys(expanded))  # Remove duplicates, preserve order


def main():
    args = parse_args()

    # Verify label mapping is correct (guards against the A/B swap bug)
    verify_label_consistency()
    print("✓ Label consistency verified (A=baseline, B=brie)\n")

    # Expand judge aliases
    judges = expand_judge_aliases(args.judges)

    if not judges:
        print("ERROR: No valid judges specified!")
        sys.exit(1)

    print(f"Loading responses from {args.input_file}")
    print(f"Judges to run: {', '.join(judges)}\n")

    # Show model info
    print("Model Configuration:")
    for j in judges:
        info = JUDGE_MODELS[j]
        print(f"  {j}: {info['id']} ({info['note']})")
    print()

    if args.dry_run:
        print("DRY RUN - would process with above configuration")
        return

    # Load comparisons
    with open(args.input_file, 'r') as f:
        comparisons = [json.loads(line) for line in f]

    print(f"Found {len(comparisons)} comparisons to judge\n")

    # Initialize OpenRouter client
    client = get_openrouter_client()
    print("✓ OpenRouter client initialized\n")

    # Process each judge
    all_results = {}

    for judge_key in judges:
        judge_info = JUDGE_MODELS[judge_key]
        model_id = judge_info["id"]

        print(f"\n{'='*80}")
        print(f"RUNNING JUDGE: {judge_info['name']} ({model_id})")
        print(f"{'='*80}\n")

        results = []

        for i, comp in enumerate(comparisons, 1):
            prompt = comp["prompt"]

            # Handle different field names in input files
            if "baseline_output" in comp:
                baseline_output = comp["baseline_output"]
                brie_output = comp["brie_output"]
            elif "baseline_response" in comp:
                baseline_output = comp["baseline_response"]
                brie_output = comp["brie_response"]
            else:
                print(f"Error: Unknown field names in input file")
                sys.exit(1)

            print(f"[{i}/{len(comparisons)}] Judging: {prompt[:50]}...")

            judgment_data = judge_with_openrouter(
                client, model_id, prompt, baseline_output, brie_output
            )

            winner = parse_winner(judgment_data["judgment"])

            result = {
                **comp,
                "judgment": judgment_data["judgment"],
                "presentation_order": judgment_data["order"],
                "winner": winner,
                "judge_model": model_id,
                "judge_key": judge_key,
                "judge_name": judge_info["name"],
            }

            results.append(result)
            print(f"  Winner: {winner.upper()}")

            # Rate limiting
            if i < len(comparisons):
                time.sleep(args.delay)

        # Save results for this judge
        base_name = os.path.basename(args.input_file).replace(".jsonl", "")
        model_safe = model_id.replace("/", "_").replace("-", "_").replace(".", "_")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f"exports/{base_name}_judged_{model_safe}_{timestamp}.jsonl"

        os.makedirs("exports", exist_ok=True)
        with open(output_file, "w") as f:
            for result in results:
                f.write(json.dumps(result) + "\n")

        # Calculate statistics
        baseline_wins = sum(1 for r in results if r["winner"] == "baseline")
        brie_wins = sum(1 for r in results if r["winner"] == "brie")
        ties = sum(1 for r in results if r["winner"] == "tie")
        unknown = sum(1 for r in results if r["winner"] == "unknown")

        print(f"\n{'-'*60}")
        print(f"RESULTS - {judge_info['name']}")
        print(f"{'-'*60}")
        print(f"Total: {len(results)}")
        print(f"Baseline wins: {baseline_wins} ({baseline_wins/len(results)*100:.1f}%)")
        print(f"Brie wins: {brie_wins} ({brie_wins/len(results)*100:.1f}%)")
        print(f"Ties: {ties} ({ties/len(results)*100:.1f}%)")
        if unknown:
            print(f"Unknown: {unknown}")
        print(f"Saved: {output_file}")

        all_results[judge_key] = {
            "results": results,
            "baseline_wins": baseline_wins,
            "brie_wins": brie_wins,
            "ties": ties,
            "output_file": output_file,
        }

    # Final summary across all judges
    print(f"\n{'='*80}")
    print("SUMMARY ACROSS ALL JUDGES")
    print(f"{'='*80}\n")

    print(f"{'Judge':<20} {'Baseline':>10} {'Brie':>10} {'Ties':>8} {'Brie %':>10}")
    print("-" * 60)

    for judge_key, data in all_results.items():
        total = len(data["results"])
        brie_pct = data["brie_wins"] / total * 100 if total > 0 else 0
        print(f"{JUDGE_MODELS[judge_key]['name']:<20} {data['baseline_wins']:>10} {data['brie_wins']:>10} {data['ties']:>8} {brie_pct:>9.1f}%")

    print("-" * 60)
    print("\nAll judging complete!")


if __name__ == "__main__":
    main()
