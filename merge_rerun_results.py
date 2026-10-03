#!/usr/bin/env python3
"""
Merge successful OpenRouter results with direct API re-runs.

For each judge, we:
1. Take all successful cases (winner != "unknown") from the original OpenRouter run
2. Add the re-run results from direct API for the failed cases
3. Save as a new _FINAL file with proper provenance tracking
"""
import json
from datetime import datetime

def merge_results(original_file, rerun_file, output_file, judge_name):
    """Merge original successful cases with re-run results."""

    # Load original results
    with open(original_file) as f:
        original = [json.loads(line) for line in f]

    # Load re-run results
    with open(rerun_file) as f:
        rerun = [json.loads(line) for line in f]

    # Filter successful cases from original (winner != "unknown")
    successful_original = [r for r in original if r.get('winner') != 'unknown']

    # Track provenance
    for r in successful_original:
        r['data_source'] = 'openrouter_original'

    for r in rerun:
        r['data_source'] = 'direct_api_rerun'

    # Combine
    merged = successful_original + rerun

    # Sort by prompt_num for consistency
    merged.sort(key=lambda x: x.get('prompt_num', 0))

    # Save
    with open(output_file, 'w') as f:
        for result in merged:
            f.write(json.dumps(result) + '\n')

    # Stats
    total = len(merged)
    baseline_wins = sum(1 for r in merged if r['winner'] == 'baseline')
    brie_wins = sum(1 for r in merged if r['winner'] == 'brie')
    ties = sum(1 for r in merged if r['winner'] == 'tie')
    unknown = sum(1 for r in merged if r['winner'] == 'unknown')

    original_count = len(successful_original)
    rerun_count = len(rerun)

    print(f"\n{'='*60}")
    print(f"{judge_name}")
    print(f"{'='*60}")
    print(f"Original successful: {original_count}")
    print(f"Re-run cases: {rerun_count}")
    print(f"Total merged: {total}")
    print(f"\nFinal Results:")
    print(f"  Baseline wins: {baseline_wins} ({baseline_wins/total*100:.1f}%)")
    print(f"  Brie wins:     {brie_wins} ({brie_wins/total*100:.1f}%)")
    print(f"  Ties:          {ties} ({ties/total*100:.1f}%)")
    print(f"  Unknown:       {unknown} ({unknown/total*100:.1f}%)")
    print(f"\nSaved to: {output_file}")

    return total, brie_wins, baseline_wins, ties, unknown


print("="*60)
print("MERGING 2026 EVALUATION RESULTS")
print("="*60)

# Claude Sonnet 4.5
merge_results(
    original_file='exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_anthropic_claude_sonnet_4_5_20260124_012523.jsonl',
    rerun_file='exports/failed_cases_sonnet_4_5_judged_anthropic_claude_sonnet_4_5_20250929_20260214_042249.jsonl',
    output_file='exports/comprehensive_eval_3b_final_CORRECTED_judged_claude_sonnet_4_5_FINAL.jsonl',
    judge_name='Claude Sonnet 4.5'
)

# GPT-5
merge_results(
    original_file='exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_openai_gpt_5_20260124_020707.jsonl',
    rerun_file='exports/failed_cases_gpt_5_judged_openai_gpt_5_20260214_043423.jsonl',
    output_file='exports/comprehensive_eval_3b_final_CORRECTED_judged_gpt_5_FINAL.jsonl',
    judge_name='GPT-5'
)

print("\n" + "="*60)
print("NOTE: For Gemini 3 Pro and Claude Haiku 4.5:")
print("  - Gemini 3 Pro: Use the complete direct API run (0% failures)")
print("    exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_google_gemini_3_pro_preview_20260212_130230.jsonl")
print("  - Claude Haiku 4.5: Use original (0% failures)")
print("    exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_anthropic_claude_haiku_4_5_20260124_011144.jsonl")
print("="*60)
