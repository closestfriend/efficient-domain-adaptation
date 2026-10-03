# Directory Reorganization - February 1, 2026

## What Changed

Reorganized from a messy nested structure into three clean, purpose-separated directories:

### Old Structure (❌ Removed)
```
~/domain-efficient-training/
├── domain-efficient-training/          # Nested duplicate!
│   ├── efficient-domain-adaptation/    # Research
│   ├── kaggle-gpu-contest/             # Contest work
│   └── multi-judge-eval/               # Evaluation
├── training-off-obsidian/              # More research
├── brie-tui/                           # Tools
├── brie-space/                         # Tools
└── brie-remote/                        # Tools
```

### New Structure (✅ Current)

```
~/research/brie-domain-adaptation/      # All BRIE research in one place
├── data/                                # Training data
├── runs/                                # Model checkpoints (brie-v2-3b, etc.)
├── scripts/                             # Training scripts
├── docs/                                # Papers, model cards, evaluations
├── evaluation/                          # Multi-judge eval framework
├── tools/                               # Helper scripts
├── .claude/                             # AI agents for research
└── HUNTER_CONTEXT.md                    # Your personal context file

~/kaggle/reasoning-traces-2026/         # Isolated contest work (deadline: Jan 12, 2026)
├── tunix/                               # TPU training framework
├── data/                                # Contest datasets
├── *.py                                 # Comparison scripts
└── README_*.md                          # Contest documentation

~/demos/                                 # Public-facing tools
├── brie-tui/                            # Terminal UI (with git history)
├── brie-space/                          # HuggingFace Space
└── brie-remote/                         # Remote inference API (with git history)
```

## Benefits

1. **Clear separation of concerns**: Research, contest work, and demos don't mix
2. **Easier to navigate**: No more nested duplicate directory names
3. **Better for archival**: After Kaggle deadline, can archive `~/kaggle/` separately
4. **Logical grouping**: All BRIE research consolidated from two locations
5. **Git history preserved**: Demo tools retain their commit history

## Backups Created

- Your `claude.md` saved to:
  - `~/research/brie-domain-adaptation/HUNTER_CONTEXT.md`
  - `~/.claude-context.md`

## Next Steps

Consider:
- Initialize git repo in `~/research/brie-domain-adaptation/` if publishing
- Add README.md to each top-level directory
- Archive `~/kaggle/` after contest ends (post Jan 12, 2026)
- Set up proper .gitignore for research directory (exclude runs/checkpoints)

---

*Migration completed: February 1, 2026*
*Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>*
