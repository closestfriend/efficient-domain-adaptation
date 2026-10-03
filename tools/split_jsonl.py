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


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser(description='Randomly split a JSONL file into train/val')
    ap.add_argument('--infile', required=True)
    ap.add_argument('--train-out', required=True)
    ap.add_argument('--val-out', required=True)
    ap.add_argument('--val-ratio', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()

    rows = list(load_jsonl(Path(args.infile)))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_ratio))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    write_jsonl(Path(args.train_out), train_rows)
    write_jsonl(Path(args.val_out), val_rows)
    print(json.dumps({
        'total': len(rows),
        'train': len(train_rows),
        'val': len(val_rows)
    }))


if __name__ == '__main__':
    main()

