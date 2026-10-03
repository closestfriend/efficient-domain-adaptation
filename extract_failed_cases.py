#!/usr/bin/env python3
"""
Extract failed evaluation cases for re-running.
Maintains academic integrity by only re-evaluating failures.
"""
import json
import sys
from pathlib import Path
from datetime import datetime

def extract_failed_cases(input_file: str, output_file: str = None):
    """Extract cases where winner == 'unknown' for re-evaluation"""

    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_file}")
        sys.exit(1)

    # Generate output filename if not provided
    if output_file is None:
        base = input_path.stem.replace('_judged', '')
        output_file = f"exports/{base}_FAILED_CASES.jsonl"

    output_path = Path(output_file)

    # Read and filter
    failed_cases = []
    total_cases = 0

    with open(input_path) as f:
        for line in f:
            total_cases += 1
            data = json.loads(line)

            if data.get('winner') == 'unknown':
                # Remove judge-specific fields for clean re-run
                clean_data = {
                    'config_name': data['config_name'],
                    'prompt_num': data['prompt_num'],
                    'prompt': data['prompt'],
                    'temperature': data['temperature'],
                    'max_tokens': data['max_tokens'],
                    'baseline_response': data['baseline_response'],
                    'baseline_length': data['baseline_length'],
                    'baseline_latency': data['baseline_latency'],
                    'brie_response': data['brie_response'],
                    'brie_length': data['brie_length'],
                    'brie_latency': data['brie_latency'],
                    'timestamp': data['timestamp'],
                }
                failed_cases.append(clean_data)

    # Write failed cases
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        for case in failed_cases:
            f.write(json.dumps(case) + '\n')

    # Report
    failure_rate = len(failed_cases) / total_cases * 100
    print(f"Extracted {len(failed_cases)} failed cases from {total_cases} total ({failure_rate:.1f}% failure rate)")
    print(f"Output: {output_path}")

    # Create metadata file
    metadata = {
        'original_file': str(input_path),
        'failed_cases_file': str(output_path),
        'total_cases': total_cases,
        'failed_cases': len(failed_cases),
        'failure_rate': failure_rate,
        'extraction_date': datetime.now().isoformat(),
    }

    metadata_path = output_path.with_suffix('.metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata: {metadata_path}")

    return failed_cases

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_failed_cases.py <input_jsonl> [output_jsonl]")
        print("\nExample:")
        print("  python extract_failed_cases.py exports/comprehensive_eval_3b_judged_gpt_5.jsonl")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    extract_failed_cases(input_file, output_file)
