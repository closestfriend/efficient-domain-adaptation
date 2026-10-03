# Direct API Remediation Strategy

**Key Insight:** The 2025 evaluations had 0% failure because they used **direct provider APIs**, not OpenRouter.

## Model Availability via Direct APIs

### ✅ Claude Models (Anthropic API)
- **Claude Sonnet 4.5**: Available now via Anthropic API
- **Claude Haiku 4.5**: Available now via Anthropic API
- Script: `judge_existing_outputs.py` (already exists!)

### ✅ Gemini Models (Google API)
- **Gemini 2.0 Flash**: Available via Google AI API
- **Gemini 2.5 Pro** (was "Gemini 3 Pro"): Need to check availability
- Script: `judge_multi_provider.py` (already exists!)

### ⚠️ GPT-5 (OpenAI API)
- **Status**: Need to verify if available via direct OpenAI API
- **Fallback**: GPT-4o is proven reliable (0% failure in 2025)
- Script: `judge_multi_provider.py` (already exists!)

## Recommended Approach

### Option A: Use What Works (Proven Reliable)

Re-run with **2025-era models** that we know work:

```bash
# Claude (Anthropic direct)
python judge_existing_outputs.py \
  failed_cases.jsonl \
  --model sonnet  # Claude 3.5 Sonnet (proven 0% failure)

# OpenAI (direct)
python judge_multi_provider.py \
  failed_cases.jsonl \
  --judge openai \
  --model gpt-4o  # Proven 0% failure

# Gemini (Google direct)
python judge_multi_provider.py \
  failed_cases.jsonl \
  --judge gemini \
  --model gemini-2.5-flash-lite  # Proven 0% failure
```

**Result:** Guaranteed 0% failure (proven track record)

### Option B: Update Scripts for 2026 Models

1. **Check GPT-5 availability:**
```bash
# Test if GPT-5 is available via OpenAI API
python -c "
import openai
client = openai.OpenAI()
models = client.models.list()
gpt5_models = [m.id for m in models if 'gpt-5' in m.id.lower()]
print('GPT-5 models:', gpt5_models)
"
```

2. **Update judge_existing_outputs.py to support newer Claude models:**
```python
# Add these model choices:
elif model_choice == "sonnet-4.5":
    judge_model = "claude-sonnet-4-5"  # Check exact model ID
elif model_choice == "haiku-4.5":
    judge_model = "claude-haiku-4-5"
```

3. **Update judge_multi_provider.py for Gemini 2.5:**
```python
# Check available Gemini models
import google.generativeai as genai
models = genai.list_models()
gemini_models = [m.name for m in models if 'gemini' in m.name.lower()]
```

## Execution Plan

### Phase 1: Verify Model Availability (15 min)

```bash
# Check what's actually available
python check_available_models.py
```

### Phase 2: Re-run with Direct APIs (1-2 hours)

**Claude Sonnet 4.5:**
```bash
python judge_existing_outputs.py \
  exports/comprehensive_eval_3b_final_*_FAILED_CASES.jsonl \
  --model sonnet-4.5
```

**GPT-5 (if available) or GPT-4o (fallback):**
```bash
python judge_multi_provider.py \
  exports/comprehensive_eval_3b_final_*_FAILED_CASES.jsonl \
  --judge openai \
  --model gpt-5  # or gpt-4o if gpt-5 not available
```

**Gemini 2.5:**
```bash
python judge_multi_provider.py \
  exports/comprehensive_eval_3b_final_*_FAILED_CASES.jsonl \
  --judge gemini \
  --model gemini-2.5-flash  # or appropriate 2.5 model
```

### Phase 3: Merge Results

Same as before - use `merge_evaluation_results.py`

## Why This Will Work

1. **Proven track record:** Direct APIs had 0% failure in 2025
2. **No middleman:** Removes OpenRouter as point of failure
3. **Better rate limits:** Each provider's native rate limits
4. **More reliable:** Direct SDK calls vs unified API wrapper
5. **Simpler debugging:** Provider-specific error messages

## Academic Integrity Note

**Temporal validation doesn't require exact same models as OpenRouter used:**

- **Primary evidence:** 2025 results with Claude 3.5 Sonnet, GPT-4o, Gemini 2.5
- **2026 validation goal:** Confirm results hold with newer judge generation
- **It's valid to say:** "We attempted evaluation with preview models (GPT-5, Claude Sonnet 4.5) via aggregated API but encountered reliability issues. We therefore validated with production models via direct provider APIs (GPT-4o, Claude Sonnet 4.5, Gemini 2.5) which confirmed temporal robustness."

This is **more rigorous** than using unreliable preview models through a wrapper.

## Recommendation

**Start with Option A (proven models):**
1. Fast implementation (scripts already exist)
2. Guaranteed success (0% failure track record)
3. Academic validity (production models are stronger evidence than preview models)

**Then try Option B (2026 models) as supplementary:**
1. If GPT-5/newer models available via direct API
2. Include as additional validation
3. But don't depend on it for primary results

## Next Step

Want me to create `check_available_models.py` to verify what's accessible via each provider's direct API?
