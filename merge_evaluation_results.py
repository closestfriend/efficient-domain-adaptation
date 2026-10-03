#!/usr/bin/env python3
"""
Merge original evaluation results with re-run results.
Maintains academic integrity by documenting all changes.
"""
import json
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

def merge_results(original_file: str, rerun_file: str, output_file: str = None):
    """
    Merge original results with re-run results.

    Rules:
    1. Keep all successful evaluations from original
    2. Replace 'unknown' winners with re-run results
    3. Document all replacements in metadata
    """

    # Validate inputs
    original_path = Path(original_file)
    rerun_path = Path(rerun_file)

    if not original_path.exists():
        print(f"Error: Original file not found: {original_file}")
        sys.exit(1)

    if not rerun_path.exists():
        print(f"Error: Re-run file not found: {rerun_file}")
        sys.exit(1)

    # Generate output filename if not provided
    if output_file is None:
        base = original_path.stem
        output_file = f"exports/{base}_MERGED_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    output_path = Path(output_file)

    # Read re-run results indexed by (config_name, prompt_num)
    rerun_results = {}
    with open(rerun_path) as f:
        for line in f:
            data = json.loads(line)
            key = (data['config_name'], data['prompt_num'])
            rerun_results[key] = data

    print(f"Loaded {len(rerun_results)} re-run results")

    # Process original file
    merged_results = []
    replacements = []
    kept_original = 0

    with open(original_path) as f:
        for line in f:
            data = json.loads(line)
            key = (data['config_name'], data['prompt_num'])

            if data.get('winner') == 'unknown':
                # Replace with re-run result if available
                if key in rerun_results:
                    rerun = rerun_results[key]

                    # Preserve original metadata, update judgment
                    merged = data.copy()
                    merged['judgment'] = rerun['judgment']
                    merged['presentation_order'] = rerun['presentation_order']
                    merged['winner'] = rerun['winner']
                    merged['judge_model'] = rerun.get('judge_model', data.get('judge_model'))

                    # Add provenance tracking
                    merged['_remediation'] = {
                        'original_winner': 'unknown',
                        'rerun_winner': rerun['winner'],
                        'rerun_date': rerun.get('timestamp', datetime.now().isoformat()),
                        'reason': 'failed_initial_evaluation'
                    }

                    merged_results.append(merged)
                    replacements.append({
                        'config_name': data['config_name'],
                        'prompt_num': data['prompt_num'],
                        'prompt': data['prompt'][:50] + '...',
                        'original': 'unknown',
                        'rerun': rerun['winner']
                    })
                else:
                    # No re-run available, keep original
                    merged_results.append(data)
                    print(f"Warning: No re-run found for {key}, keeping 'unknown'")
            else:
                # Keep successful original evaluation
                merged_results.append(data)
                kept_original += 1

    # Write merged results
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        for result in merged_results:
            f.write(json.dumps(result) + '\n')

    # Calculate statistics
    final_unknown = sum(1 for r in merged_results if r['winner'] == 'unknown')

    # Report
    print(f"\n{'='*60}")
    print(f"MERGE COMPLETE")
    print(f"{'='*60}")
    print(f"Original file: {original_path.name}")
    print(f"Re-run file: {rerun_path.name}")
    print(f"Output file: {output_path}")
    print(f"\nStatistics:")
    print(f"  Total cases: {len(merged_results)}")
    print(f"  Kept from original (successful): {kept_original}")
    print(f"  Replaced with re-runs: {len(replacements)}")
    print(f"  Final 'unknown' count: {final_unknown}")
    print(f"  Final failure rate: {final_unknown/len(merged_results)*100:.1f}%")

    # Create detailed metadata
    metadata = {
        'merge_date': datetime.now().isoformat(),
        'original_file': str(original_path),
        'rerun_file': str(rerun_path),
        'output_file': str(output_path),
        'statistics': {
            'total_cases': len(merged_results),
            'kept_original': kept_original,
            'replaced_with_reruns': len(replacements),
            'final_unknown': final_unknown,
            'final_failure_rate': final_unknown/len(merged_results)*100
        },
        'replacements': replacements
    }

    metadata_path = output_path.with_suffix('.merge_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMetadata saved: {metadata_path}")

    # Calculate final win rates
    winners = defaultdict(int)
    for r in merged_results:
        winners[r['winner']] += 1

    print(f"\nFinal Win Distribution:")
    for winner, count in sorted(winners.items()):
        pct = count / len(merged_results) * 100
        print(f"  {winner}: {count} ({pct:.1f}%)")

    return merged_results, metadata

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python merge_evaluation_results.py <original_file> <rerun_file> [output_file]")
        print("\nExample:")
        print("  python merge_evaluation_results.py \\")
        print("    exports/comprehensive_eval_3b_judged_gpt_5_20260124.jsonl \\")
        print("    exports/comprehensive_eval_3b_FAILED_CASES_judged_gpt_5_RERUN.jsonl")
        sys.exit(1)

    original = sys.argv[1]
    rerun = sys.argv[2]
    output = sys.argv[3] if len(sys.argv) > 3 else None

    merge_results(original, rerun, output)
