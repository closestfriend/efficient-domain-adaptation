#!/usr/bin/env python3
"""
Extract preference pairs from evaluation results for DPO training.

Outputs format:
{
  "prompt": "...",
  "chosen": "<winning response>",
  "rejected": "<losing response>",
  "judge": "model name",
  "reasoning": "why chosen was preferred"
}
"""
import json
import re
import glob
import argparse
from collections import defaultdict


def parse_winner(judgment_text: str) -> str:
    """Parse winner from judgment (JSON or text)."""
    # Try JSON first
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

    # Regex for truncated JSON
    match = re.search(r'"winner":\s*"([AB]|Tie)"', judgment_text, re.IGNORECASE)
    if match:
        w = match.group(1).upper()
        if w == "A":
            return "baseline"
        elif w == "B":
            return "brie"
        elif w == "TIE":
            return "tie"

    # Text parsing
    jl = judgment_text.lower()
    if "winner: a" in jl or "winner:a" in jl or "winner: response a" in jl:
        return "baseline"
    elif "winner: b" in jl or "winner:b" in jl or "winner: response b" in jl:
        return "brie"
    elif "winner: tie" in jl:
        return "tie"

    return "unknown"


def extract_reasoning(judgment_text: str) -> str:
    """Extract reasoning from judgment."""
    # Try JSON first
    try:
        data = json.loads(judgment_text)
        return data.get("reasoning", "")
    except:
        pass

    # Text parsing - look for "Reasoning:" line
    match = re.search(r'[Rr]easoning:\s*(.+?)(?:\n|$)', judgment_text, re.DOTALL)
    if match:
        return match.group(1).strip()[:500]  # Limit length

    return ""


def main():
    parser = argparse.ArgumentParser(description="Extract preference pairs for DPO training")
    parser.add_argument("--output", "-o", default="data/preferences.jsonl", help="Output file")
    parser.add_argument("--judges", "-j", nargs="+", help="Filter by judge (e.g., gpt-5 sonnet-4.5)")
    parser.add_argument("--min-agreement", type=int, default=1, help="Minimum judges that must agree")
    parser.add_argument("--brie-only", action="store_true", help="Only include pairs where Brie won")
    args = parser.parse_args()

    # Find all judged files
    files = glob.glob("exports/*judged*.jsonl") + glob.glob("exports/*CORRECTED.jsonl")
    files = [f for f in files if "intermediate" not in f]

    print(f"Found {len(files)} evaluation files")

    # Group results by prompt
    prompt_results = defaultdict(list)

    for filepath in sorted(set(files)):
        try:
            results = [json.loads(line) for line in open(filepath)]
        except Exception as e:
            print(f"  Skipping {filepath}: {e}")
            continue

        # Determine judge from filename or content
        if "haiku_4_5" in filepath or "haiku-4.5" in filepath:
            judge = "haiku-4.5"
        elif "sonnet_4_5" in filepath or "sonnet-4.5" in filepath:
            judge = "sonnet-4.5"
        elif "gpt_5" in filepath or "gpt-5" in filepath:
            judge = "gpt-5"
        elif "gemini_3" in filepath or "gemini-3" in filepath:
            judge = "gemini-3"
        elif "gpt_4o" in filepath:
            judge = "gpt-4o"
        elif "gemini_2" in filepath:
            judge = "gemini-2.5"
        elif "sonnet" in filepath.lower():
            judge = "sonnet-3.5"
        else:
            judge = "unknown"

        # Filter by judge if specified
        if args.judges and judge not in args.judges:
            continue

        for r in results:
            if "judgment" not in r:
                continue

            winner = parse_winner(r["judgment"])
            if winner in ["tie", "unknown"]:
                continue  # Skip ties and unknowns

            prompt = r.get("prompt", "")
            baseline = r.get("baseline_response") or r.get("baseline_output", "")
            brie = r.get("brie_response") or r.get("brie_output", "")
            reasoning = extract_reasoning(r["judgment"])

            if not prompt or not baseline or not brie:
                continue

            prompt_results[prompt].append({
                "winner": winner,
                "baseline": baseline,
                "brie": brie,
                "judge": judge,
                "reasoning": reasoning,
                "source": filepath.split("/")[-1]
            })

    print(f"Found {len(prompt_results)} unique prompts with judgments")

    # Extract preference pairs
    preferences = []

    for prompt, judgments in prompt_results.items():
        # Count votes
        brie_votes = sum(1 for j in judgments if j["winner"] == "brie")
        baseline_votes = sum(1 for j in judgments if j["winner"] == "baseline")

        # Get representative judgment (first one with majority vote)
        if brie_votes > baseline_votes:
            winner = "brie"
            vote_count = brie_votes
        elif baseline_votes > brie_votes:
            winner = "baseline"
            vote_count = baseline_votes
        else:
            continue  # Skip if tied votes

        if vote_count < args.min_agreement:
            continue

        if args.brie_only and winner != "brie":
            continue

        # Get first judgment with matching winner for reasoning
        rep = next(j for j in judgments if j["winner"] == winner)

        # Create preference pair
        if winner == "brie":
            chosen = rep["brie"]
            rejected = rep["baseline"]
        else:
            chosen = rep["baseline"]
            rejected = rep["brie"]

        preferences.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "winner": winner,
            "judge_votes": f"{brie_votes} brie / {baseline_votes} baseline",
            "reasoning": rep["reasoning"],
            "judges": list(set(j["judge"] for j in judgments))
        })

    print(f"Extracted {len(preferences)} preference pairs")

    # Stats
    brie_wins = sum(1 for p in preferences if p["winner"] == "brie")
    baseline_wins = sum(1 for p in preferences if p["winner"] == "baseline")
    print(f"  Brie wins: {brie_wins}")
    print(f"  Baseline wins: {baseline_wins}")

    # Save
    import os
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    with open(args.output, "w") as f:
        for p in preferences:
            f.write(json.dumps(p) + "\n")

    print(f"\nSaved to {args.output}")

    # Show sample
    if preferences:
        print("\n=== SAMPLE PREFERENCE PAIR ===")
        sample = preferences[0]
        print(f"Prompt: {sample['prompt'][:80]}...")
        print(f"Winner: {sample['winner']}")
        print(f"Votes: {sample['judge_votes']}")
        print(f"Judges: {sample['judges']}")
        print(f"Reasoning: {sample['reasoning'][:200]}...")


if __name__ == "__main__":
    main()
