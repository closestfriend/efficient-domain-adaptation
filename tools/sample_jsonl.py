#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path


def load_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def trim(s: str, n: int = 200) -> str:
    return (s[: n - 1] + '…') if len(s) > n else s


def print_sft_row(row: dict, idx: int):
    meta = row.get('meta', {})
    src = meta.get('source') or meta.get('source_type') or ''
    var = meta.get('variant')
    print(f"[{idx}] source={src} variant={var}")
    msgs = row.get('messages', [])
    for m in msgs:
        role = m.get('role')
        content = m.get('content', '')
        print(f"  - {role}: {trim(content, 280)}")


def print_pref_row(row: dict, idx: int):
    meta = row.get('meta', {})
    src = meta.get('source') or ''
    pair = meta.get('pair') or ''
    print(f"[{idx}] source={src} pair={pair}")
    prompt = row.get('prompt', [])
    if prompt:
        pc = prompt[-1].get('content', '')
        print(f"  - prompt: {trim(pc, 280)}")
    chosen = row.get('chosen', '')
    rejected = row.get('rejected', '')
    print(f"  - chosen:  {trim(chosen, 280)}")
    print(f"  - rejected:{trim(rejected, 280)}")


def main():
    ap = argparse.ArgumentParser(description='Sample N random rows from a JSONL dataset and pretty-print')
    ap.add_argument('--file', required=True, help='Path to JSONL file')
    ap.add_argument('-n', '--num', type=int, default=10, help='Number of samples to print')
    ap.add_argument('--seed', type=int, default=42, help='RNG seed')
    args = ap.parse_args()

    path = Path(args.file)
    rows = list(load_jsonl(path))
    if not rows:
        print('No rows found')
        return
    random.Random(args.seed).shuffle(rows)
    k = min(args.num, len(rows))
    print(f"File: {path}  (total={len(rows)})  showing={k}")
    for i, row in enumerate(rows[:k], 1):
        if 'messages' in row:
            print_sft_row(row, i)
        elif 'chosen' in row and 'rejected' in row:
            print_pref_row(row, i)
        else:
            print(f"[{i}] keys={list(row.keys())}")
        print('-' * 60)


if __name__ == '__main__':
    main()

