# 2026 Evaluation Remediation - Quick Start Guide

**Last updated:** 2026-01-31

## Prerequisites

- [x] Review `2026_EVALUATION_REMEDIATION_PLAN.md`
- [x] Backup all original evaluation files
- [x] OPENROUTER_API_KEY environment variable set

## Step-by-Step Execution

### Phase 1: Apply Fixes to Judge Script

**1.1 Backup original script:**
```bash
cd /Users/hnsk/domain-efficient-training/training-off-obsidian
cp judge_openrouter.py judge_openrouter.py.backup.$(date +%Y%m%d)
```

**1.2 Apply configuration changes:**

Edit `judge_openrouter.py` line 268-280:

```python
# BEFORE (current):
max_retries = 3
max_tokens = 2048
timeout = 120

# AFTER (remediated):
max_retries = 5
max_tokens = 4096
timeout = 180
```

And at line 472 (or wherever the delay parameter is used):

```python
# Change default delay from 0.5 to 2.0
parser.add_argument(
    "--delay",
    type=float,
    default=2.0,  # Changed from 0.5
    help="Delay between API calls in seconds (default: 2.0)"
)
```

**1.3 Test with sample:**

```bash
# Create small test file
head -3 exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED.jsonl > test_sample.jsonl

# Test GPT-5
python judge_openrouter.py test_sample.jsonl --judges gpt-5 --delay 2.0

# Verify it completes successfully
```

---

### Phase 2: Extract Failed Cases

**2.1 GPT-5 failures:**
```bash
python extract_failed_cases.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_openai_gpt_5_20260124_020707.jsonl

# Output: exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_FAILED_CASES.jsonl
```

**2.2 Claude Sonnet 4.5 failures:**
```bash
python extract_failed_cases.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_anthropic_claude_sonnet_4_5_20260124_012523.jsonl
```

**2.3 Gemini 3 Pro failures:**
```bash
python extract_failed_cases.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_google_gemini_3_pro_preview_20260124_023855.jsonl
```

---

### Phase 3: Re-run Failed Cases

**3.1 Re-run GPT-5 (23 failed cases):**
```bash
python judge_openrouter.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_FAILED_CASES.jsonl \
  --judges gpt-5 \
  --delay 2.0

# Expected output: comprehensive_eval_3b_final_*_FAILED_CASES_judged_openai_gpt_5_YYYYMMDD_HHMMSS.jsonl
```

**3.2 Re-run Claude Sonnet 4.5 (15 failed cases):**
```bash
python judge_openrouter.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_FAILED_CASES.jsonl \
  --judges sonnet-4.5 \
  --delay 2.0
```

**3.3 Re-run Gemini 3 Pro (22 failed cases):**
```bash
python judge_openrouter.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_FAILED_CASES.jsonl \
  --judges gemini-3 \
  --delay 2.0
```

---

### Phase 4: Merge Results

**4.1 Merge GPT-5:**
```bash
python merge_evaluation_results.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_openai_gpt_5_20260124_020707.jsonl \
  exports/comprehensive_eval_3b_final_*_FAILED_CASES_judged_openai_gpt_5_*.jsonl \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_openai_gpt_5_FINAL.jsonl

# Verify: Should have 0-3 unknown (target: <5%)
```

**4.2 Merge Claude Sonnet 4.5:**
```bash
python merge_evaluation_results.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_anthropic_claude_sonnet_4_5_20260124_012523.jsonl \
  exports/comprehensive_eval_3b_final_*_FAILED_CASES_judged_anthropic_claude_sonnet_4_5_*.jsonl \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_anthropic_claude_sonnet_4_5_FINAL.jsonl
```

**4.3 Merge Gemini 3 Pro:**
```bash
python merge_evaluation_results.py \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_google_gemini_3_pro_preview_20260124_023855.jsonl \
  exports/comprehensive_eval_3b_final_*_FAILED_CASES_judged_google_gemini_3_pro_preview_*.jsonl \
  exports/comprehensive_eval_3b_final_20251018_175044_CORRECTED_judged_google_gemini_3_pro_preview_FINAL.jsonl
```

---

### Phase 5: Out-of-Domain Evaluation

**5.1 Verify out-of-domain prompts exist:**
```bash
# Check if prompts file exists
ls -lh exports/out_of_domain_prompts.jsonl

# If not, you'll need to create it first
```

**5.2 Generate model responses:**
```bash
# This step requires the model inference script
# Check if you have generate_comparisons.py or similar

python generate_comparisons.py \
  --prompts exports/out_of_domain_prompts.jsonl \
  --baseline-model Qwen/Qwen2.5-3B-Instruct \
  --brie-model closestfriend/brie-v2-3b \
  --output exports/out_of_domain_3b_$(date +%Y%m%d_%H%M%S).jsonl \
  --max-tokens 512 \
  --temperature 0.75
```

**5.3 Run all 2026 judges on out-of-domain:**
```bash
# Run all 4 judges
python judge_openrouter.py \
  exports/out_of_domain_3b_YYYYMMDD_HHMMSS.jsonl \
  --judges haiku-4.5 sonnet-4.5 gpt-5 gemini-3 \
  --delay 2.0
```

---

### Phase 6: Validation & Documentation

**6.1 Calculate final statistics:**
```bash
# Run verification script
python verify_all_judged_files.py exports/*_FINAL.jsonl

# Expected output:
# - All judges <5% unknown
# - Win rates consistent across judges
# - No systematic biases
```

**6.2 Generate summary report:**
```bash
python summarize_judge_results.py exports/*_FINAL.jsonl > FINAL_2026_RESULTS.txt
```

**6.3 Update paper appendix:**
- Add failure rates and remediation details to Appendix E
- Include merge metadata in supplementary materials
- Update figure with final 2026 results

---

## Success Checklist

- [ ] All configuration changes applied and tested
- [ ] Failed cases extracted (GPT-5: 23, Sonnet: 15, Gemini: 22)
- [ ] Re-runs completed with <5% new failures
- [ ] Results merged with provenance tracking
- [ ] Out-of-domain responses generated
- [ ] Out-of-domain judged by all 4 models
- [ ] Final failure rate <3% across all judges
- [ ] Metadata files generated for all merges
- [ ] Paper appendix updated
- [ ] All scripts and data committed to version control

---

## File Organization

```
exports/
├── [ORIGINAL] comprehensive_eval_3b_*_judged_*_20260124_*.jsonl  # Keep for provenance
├── [EXTRACTED] comprehensive_eval_3b_*_FAILED_CASES.jsonl        # Failed cases
├── [RERUN] *_FAILED_CASES_judged_*_RERUN.jsonl                   # Re-run results
├── [FINAL] *_judged_*_FINAL.jsonl                                # Merged final results
└── [METADATA] *.metadata.json, *.merge_metadata.json             # Provenance tracking
```

---

## Troubleshooting

**If re-runs still fail:**
1. Check API key: `echo $OPENROUTER_API_KEY`
2. Test individual model: `curl https://openrouter.ai/api/v1/models`
3. Increase timeout further (180s → 300s)
4. Try different time of day (less API load)
5. Check OpenRouter status page

**If Gemini continues to fail:**
- Remove JSON schema requirement
- Use text-based parsing only
- Consider excluding Gemini 3 Pro from temporal validation

---

## Notes

- All original files preserved (never overwrite!)
- Merge metadata tracks every replacement
- Re-run only what failed (academic integrity)
- Document everything in paper appendix

---

## Questions?

See `2026_EVALUATION_REMEDIATION_PLAN.md` for detailed rationale and methodology.
