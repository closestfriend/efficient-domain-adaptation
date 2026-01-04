# Repository Cleanup Plan

## Current State: 26 Python scripts in root directory

Goal: Keep only core research scripts public, move utilities/experimental code to local or subdirectories.

---

## ✅ KEEP PUBLIC (Core Research - 8 scripts)

### Training Scripts (3) - Published Models Only
```
train_brie_v2_3b.py        # Qwen 2.5 3B (flagship, 91.2%)
train_brie_llama_3b.py     # Llama 3.2 3B (cross-arch, 80.4%)
train_brie_v2.py           # Qwen 2.5 0.5B (foundational, 72%)
```

### Evaluation Framework (3)
```
judge_multi_provider.py           # Multi-judge evaluation (core methodology)
compare_all_judges.py             # Judge comparison (inter-judge agreement)
comprehensive_evaluation_suite.py # Complete evaluation pipeline
```

### Paper Generation (2)
```
convert_paper_to_pdf.py    # PDF generation from markdown
generate_paper_figures.py  # Figure generation for paper
```

---

## 🗑️ REMOVE OR MOVE TO `/utils/` (18 scripts)

### Experimental Training Scripts (7) - Not in published research
```
train_brie_llama_1b.py      ❌ Not in paper
train_brie_qwen3_0.6b.py    ❌ Mentioned but not core (30% performance)
train_brie_llama4_scout.py  ❌ Experimental
train_brie_mistral_3b.py    ❌ Experimental
train_brie_mistral_24b.py   ❌ Experimental
train_brie_v2_7b.py         ❌ Experimental
```

**Action:** Move to `/experimental/` or delete if no longer useful

### Test Scripts (6) - One-off testing
```
test_baseline_qwen.py            ❌ One-off test
test_brie_qwen3_0.6b.py          ❌ One-off test
test_brie_v2.py                  ❌ One-off test
test_llm_as_judge_claude.py      ❌ One-off test
test_out_of_domain.py            ❌ One-off test
test_philosophy_comparison.py    ❌ One-off test
```

**Action:** Move to `/utils/testing/` or delete

### Analysis & Utility Scripts (5)
```
analyze_comparison_runs.py   ❌ One-off analysis
analyze_wins_and_losses.py   ❌ One-off analysis
fix_winner_labels.py         ❌ One-off fix
verify_all_judged_files.py   ❌ Verification utility
judge_existing_outputs.py    ❌ Utility (re-judge existing data)
summarize_judge_results.py   ⚠️  MAYBE KEEP (useful for reproducing analysis)
```

**Action:**
- Delete one-offs
- Keep `summarize_judge_results.py` if it's used for results in paper
- Move rest to `/utils/`

---

## 📁 Proposed New Structure

```
efficient-domain-adaptation/
├── train_brie_v2_3b.py              # Qwen 2.5 3B
├── train_brie_llama_3b.py           # Llama 3.2 3B
├── train_brie_v2.py                 # Qwen 2.5 0.5B
├── judge_multi_provider.py          # Multi-judge evaluation
├── compare_all_judges.py            # Judge comparison
├── comprehensive_evaluation_suite.py # Evaluation pipeline
├── convert_paper_to_pdf.py          # PDF generation
├── generate_paper_figures.py        # Figure generation
├── summarize_judge_results.py       # Results analysis (optional)
├── scripts/                         # RunPod/cloud training scripts (keep)
├── utils/                           # NEW: Utilities
│   ├── testing/                     # Test scripts
│   └── analysis/                    # Analysis scripts
├── experimental/                    # NEW: Experimental training
│   ├── train_brie_mistral_*.py
│   ├── train_brie_llama4_scout.py
│   └── train_brie_qwen3_0.6b.py
└── data/
└── docs/
└── exports/
```

---

## Recommended Actions

### Priority 1: Delete (if no longer needed)
```bash
rm test_*.py                     # 6 one-off test scripts
rm analyze_*.py                  # 2 one-off analysis scripts
rm fix_winner_labels.py          # One-off fix
rm verify_all_judged_files.py    # Utility
```

### Priority 2: Archive experimental models
```bash
mkdir -p experimental
mv train_brie_llama_1b.py experimental/
mv train_brie_qwen3_0.6b.py experimental/
mv train_brie_llama4_scout.py experimental/
mv train_brie_mistral_*.py experimental/
mv train_brie_v2_7b.py experimental/
```

### Priority 3: Organize utilities (optional)
```bash
mkdir -p utils
mv judge_existing_outputs.py utils/
# Keep or delete others based on usefulness
```

---

## Impact

**Before:** 26 Python scripts (cluttered, unclear what's core)
**After:** 8-9 core scripts (clear, focused on published research)

**Benefits:**
- ✅ Clearer what code is actually used in the paper
- ✅ Easier for others to reproduce results
- ✅ Less maintenance burden
- ✅ Professional, focused repository

---

## Questions to Answer:

1. **Experimental models** - Keep in `/experimental/` or delete entirely?
2. **Test scripts** - Any worth keeping for reproduction, or all one-offs?
3. **summarize_judge_results.py** - Used in paper results generation?
4. **judge_existing_outputs.py** - Useful utility or one-off?

---

## My Recommendation:

**Aggressive cleanup (recommended):**
- Keep 8 core scripts (3 training + 3 evaluation + 2 paper generation)
- Delete all test scripts (not needed for reproduction)
- Move experimental training to `/experimental/` folder (keep for reference)
- Delete one-off analysis/fix scripts

**Result:** Clean, focused repo that makes your research reproducible and clear.

Want me to execute this cleanup?
