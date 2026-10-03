#!/usr/bin/env python3
"""
Apply remediation fixes to judge_openrouter.py
Automates the configuration changes described in the remediation plan.
"""
import sys
from pathlib import Path
from datetime import datetime
import re

def apply_fixes():
    """Apply configuration fixes to judge_openrouter.py"""

    script_path = Path("judge_openrouter.py")
    if not script_path.exists():
        print(f"Error: {script_path} not found!")
        print("Make sure you're running this from the training-off-obsidian directory")
        sys.exit(1)

    # Create backup
    backup_path = Path(f"judge_openrouter.py.backup.{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    print(f"Creating backup: {backup_path}")
    script_path.write_text(backup_path.write_text(script_path.read_text()))

    # Read original
    content = script_path.read_text()
    original_content = content

    # Apply fixes
    changes = []

    # Fix 1: Increase max_retries from 3 to 5
    if "max_retries = 3" in content:
        content = content.replace("max_retries = 3", "max_retries = 5")
        changes.append("✓ Increased max_retries: 3 → 5")
    else:
        print("Warning: Could not find 'max_retries = 3' pattern")

    # Fix 2: Increase max_tokens from 2048 to 4096
    pattern = r'max_tokens=2048,'
    if re.search(pattern, content):
        content = re.sub(pattern, 'max_tokens=4096,', content)
        changes.append("✓ Increased max_tokens: 2048 → 4096")
    else:
        print("Warning: Could not find 'max_tokens=2048' pattern")

    # Fix 3: Increase timeout from 120 to 180
    pattern = r'timeout=120,'
    if re.search(pattern, content):
        content = re.sub(pattern, 'timeout=180,', content)
        changes.append("✓ Increased timeout: 120s → 180s")
    else:
        print("Warning: Could not find 'timeout=120' pattern")

    # Fix 4: Change default delay from 0.5 to 2.0
    pattern = r'default=0\.5,'
    if re.search(pattern, content):
        content = re.sub(pattern, 'default=2.0,', content)
        changes.append("✓ Increased default delay: 0.5s → 2.0s")
    else:
        print("Warning: Could not find delay default=0.5 pattern")

    # Check if any changes were made
    if content == original_content:
        print("\n❌ No changes were applied!")
        print("The script may have already been modified or patterns don't match.")
        print(f"Check the backup: {backup_path}")
        sys.exit(1)

    # Write updated content
    script_path.write_text(content)

    # Report
    print(f"\n{'='*60}")
    print("REMEDIATION FIXES APPLIED")
    print(f"{'='*60}")
    for change in changes:
        print(change)

    print(f"\nOriginal backed up to: {backup_path}")
    print(f"Updated script: {script_path}")

    # Show diff summary
    print(f"\n{'='*60}")
    print("CONFIGURATION SUMMARY")
    print(f"{'='*60}")
    print("max_retries:  3 → 5   (more attempts for API timeouts)")
    print("max_tokens:   2048 → 4096   (prevent response truncation)")
    print("timeout:      120s → 180s   (allow slower models to complete)")
    print("delay:        0.5s → 2.0s   (reduce rate limit issues)")

    print(f"\n{'='*60}")
    print("NEXT STEPS")
    print(f"{'='*60}")
    print("1. Test with sample: python judge_openrouter.py test_sample.jsonl --judges gpt-5")
    print("2. Extract failed cases: python extract_failed_cases.py <judged_file>")
    print("3. Re-run failures: python judge_openrouter.py <failed_cases> --judges <judge>")
    print("4. Merge results: python merge_evaluation_results.py <original> <rerun>")
    print("\nSee REMEDIATION_QUICKSTART.md for detailed instructions.")

if __name__ == "__main__":
    print("2026 Evaluation Remediation - Automatic Fix Application")
    print("="*60)

    try:
        apply_fixes()
    except Exception as e:
        print(f"\n❌ Error applying fixes: {e}")
        sys.exit(1)
