# 2026 Evaluation Remediation Plan

**Date:** 2026-01-31
**Status:** DRAFT
**Purpose:** Fix failed 2026 re-evaluation runs while maintaining academic rigor

---

## Executive Summary

The 2026 temporal validation evaluations experienced high failure rates (26-40%) due to API reliability issues and configuration problems. The 2025 baseline evaluations remain valid (0% failure rate). This document outlines a rigorous remediation plan.

---

## Failure Analysis

### Observed Issues:

| Judge | Total | Success | Unknown | Failure Rate | Primary Cause |
|-------|-------|---------|---------|--------------|---------------|
| **GPT-5** | 57 | 34 | 23 | 40.4% | API timeouts/unavailability |
| **Claude Sonnet 4.5** | 57 | 42 | 15 | 26.3% | Response truncation mid-JSON |
| **Gemini 3 Pro** | 57 | 35 | 22 | 38.6% | JSON parsing + timeouts |
| **Claude Haiku 4.5** | 57 | 57 | 0 | 0.0% | ✅ No issues |

### Root Causes:

1. **API Timeouts (GPT-5, Gemini 3 Pro)**
   - Evidence: Majority of failures are "ERROR: Empty response"
   - Likely cause: Preview models with limited availability on OpenRouter
   - Current timeout: 120 seconds
   - Current retries: 3 attempts with exponential backoff

2. **Response Truncation (Claude Sonnet 4.5)**
   - Evidence: All failures are partial JSON responses
   - Cause: Hitting max_tokens=2048 limit mid-generation
   - Pattern: Responses cut off during reasoning sections

3. **JSON Schema Incompatibility (Gemini 3 Pro)**
   - Evidence: Mix of truncated JSON and timeouts
   - Possible cause: Strict JSON schema not fully supported

---

## Proposed Fixes

### 1. Configuration Changes (`judge_openrouter.py`)

**Current settings (line 268-280):**
```python
max_retries = 3
max_tokens = 2048
timeout = 120  # 2 minutes
```

**Proposed changes:**
```python
max_retries = 5  # Increase from 3
max_tokens = 4096  # Double from 2048 to prevent truncation
timeout = 180  # Increase from 120s (3 minutes)
delay = 2.0  # Increase from 0.5s default
```

**Justification:**
- More retries accommodate temporary API unavailability
- Higher max_tokens prevents mid-response truncation (Claude Sonnet 4.5)
- Longer timeout allows slower frontier models to complete
- Longer delays reduce rate limit issues

### 2. Gemini-Specific Fix

**Option A (Preferred):** Fallback to text parsing
```python
# Try JSON schema first, fallback to text if fails
try:
    response = client.chat.completions.create(..., response_format=JUDGE_SCHEMA)
except:
    # Retry without JSON schema
    response = client.chat.completions.create(..., response_format=None)
```

**Option B:** Use simpler JSON schema (less strict)

### 3. Enhanced Error Logging

Add detailed logging for each failure:
- Exact error message
- Response length if partial
- Which retry attempt failed
- Timestamp for rate limit analysis

---

## Execution Plan

### Phase 1: Fix Configuration ✅

1. Create backup of current `judge_openrouter.py`
2. Apply configuration changes
3. Test with 2-3 sample prompts per judge
4. Verify fixes address root causes

### Phase 2: Re-run Failed Evaluations Only 🔄

**Principle:** Only re-evaluate cases that failed (academic integrity)

For each judge with failures:
1. Extract prompts that resulted in "unknown" winner
2. Create filtered input file with only failed cases
3. Re-run judge on failed cases only
4. Merge results with original successful evaluations

**Example:**
```bash
# Extract failed cases from GPT-5 run
jq 'select(.winner == "unknown")' \
  comprehensive_eval_3b_final_CORRECTED_judged_openai_gpt_5_20260124.jsonl \
  > gpt5_failed_cases.jsonl

# Re-run with fixed configuration
python judge_openrouter.py gpt5_failed_cases.jsonl --judges gpt-5 --delay 2.0

# Merge results
python merge_evaluation_results.py \
  --original comprehensive_eval_3b_final_CORRECTED_judged_openai_gpt_5_20260124.jsonl \
  --rerun gpt5_failed_cases_judged_openai_gpt_5_RERUN.jsonl \
  --output comprehensive_eval_3b_final_CORRECTED_judged_openai_gpt_5_FINAL.jsonl
```

### Phase 3: Out-of-Domain Generation 📝

**Critical:** Out-of-domain responses were never generated!

1. Verify out-of-domain prompts exist
2. Generate baseline and brie responses using same configuration as 2025
3. Run all 4 judges on complete out-of-domain set
4. Document generation parameters for reproducibility

### Phase 4: Validation & Documentation 📊

1. Verify all re-runs have 0% failure rate (or document remaining issues)
2. Calculate final win rates with complete data
3. Document all changes in supplementary materials
4. Update paper appendix with:
   - Initial failure rates
   - Remediation steps taken
   - Final complete results
   - Comparison of 2025 vs 2026 judges

---

## Academic Integrity Measures

### Transparency Requirements:

1. **Document all failures:** Report initial failure rates in appendix
2. **Preserve original data:** Keep all original files with timestamps
3. **Track all re-runs:** Version control all scripts and results
4. **Report methodology changes:** Document configuration changes in paper

### Files to Preserve:

- ✅ Original 2026 evaluation files (with failures)
- ✅ Modified scripts (version controlled)
- ✅ Re-run results (clearly labeled)
- ✅ Merge logs showing which cases were re-evaluated

### Appendix Section (Draft):

> **Appendix E: 2026 Re-Evaluation Methodology**
>
> The 2026 temporal validation initially experienced technical failures due to API
> reliability issues with preview frontier models (GPT-5: 40% failure rate, Claude
> Sonnet 4.5: 26%, Gemini 3 Pro: 39%). We identified root causes (API timeouts,
> response truncation, JSON parsing issues) and remediated by:
>
> 1. Increasing timeout limits (120s → 180s)
> 2. Increasing max_tokens (2048 → 4096)
> 3. Adding additional retry logic (3 → 5 attempts)
> 4. Re-running only failed cases with updated configuration
>
> All original evaluation files with timestamps are preserved in the supplementary
> materials. The final results incorporate both initially successful evaluations and
> remediated re-runs.

---

## Timeline

- **Day 1:** Apply fixes, test with samples
- **Day 2:** Re-run GPT-5 failures (23 cases)
- **Day 3:** Re-run Claude Sonnet 4.5 failures (15 cases)
- **Day 4:** Re-run Gemini 3 Pro failures (22 cases)
- **Day 5:** Generate out-of-domain responses
- **Day 6:** Run all judges on out-of-domain
- **Day 7:** Validate, merge results, update paper

---

## Success Criteria

- ✅ All 4 judges achieve <5% failure rate on re-runs
- ✅ Out-of-domain evaluations complete (0% missing)
- ✅ Total unknown winners across all judges: <3%
- ✅ Full documentation of remediation in supplementary materials
- ✅ Reproducible scripts and data available

---

## Notes

- The 2025 evaluations remain the primary evidence (0% failure rate)
- 2026 serves as temporal validation to show results hold with newer judges
- High academic standards require full transparency about failures and remediation
- All original data preserved for reproducibility

---

## Next Steps

1. Review and approve this plan
2. Create backup of all current files
3. Implement fixes in `judge_openrouter.py`
4. Begin Phase 1 testing
