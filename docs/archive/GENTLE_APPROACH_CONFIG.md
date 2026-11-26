# Gentle API Approach - Conservative Configuration

**Philosophy:** Prioritize reliability over speed. Academic research doesn't have deadlines like production systems.

## Recommended Conservative Settings

### For Frontier/Preview Models (GPT-5, Gemini 3 Pro, Claude Sonnet 4.5)

```python
# In judge_openrouter.py

# Retry configuration
max_retries = 10  # Up from 3 - be very patient
initial_backoff = 5  # Start at 5s instead of 2^0=1s
max_backoff = 120  # Cap at 2 minutes

# Request configuration
max_tokens = 4096  # Prevent truncation
timeout = 300  # 5 minutes (up from 2 minutes)

# Rate limiting
base_delay = 10.0  # 10 seconds between requests (up from 0.5s)
jitter = 3.0  # Add random 0-3s jitter to avoid thundering herd
```

### Updated Retry Logic (with progress saving)

```python
def judge_with_openrouter_gentle(client, model_id, prompt, baseline, brie, progress_file=None):
    """Gentle approach with progress saving"""

    max_retries = 10
    initial_backoff = 5
    max_backoff = 120

    for attempt in range(max_retries):
        try:
            # Log attempt
            print(f"  Attempt {attempt + 1}/{max_retries}...", end=" ", flush=True)

            response = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0.3,
                max_tokens=4096,
                timeout=300,  # 5 minutes
                response_format=JUDGE_SCHEMA
            )

            judgment = response.choices[0].message.content
            print("✓")

            # Save progress immediately
            if progress_file:
                save_progress(progress_file, result)

            return {"judgment": judgment, "order": order}

        except Exception as e:
            error_msg = str(e)
            print(f"✗ ({error_msg[:30]}...)")

            if attempt < max_retries - 1:
                # Progressive backoff: 5s, 10s, 20s, 40s, 80s, 120s, 120s...
                backoff = min(initial_backoff * (2 ** attempt), max_backoff)

                # Add jitter (0-3 seconds random)
                jitter = random.uniform(0, 3)

                wait_time = backoff + jitter
                print(f"  Waiting {wait_time:.1f}s before retry...")
                time.sleep(wait_time)
            else:
                print(f"  All {max_retries} attempts failed")
                return {"judgment": f"ERROR: {error_msg}", "order": order}
```

## Timeline Estimates

With these conservative settings:

**For 57 evaluation cases:**
- Average time per request: 30-60 seconds (API processing)
- Delay between requests: 10 seconds
- Expected runtime: **~40-60 minutes per judge** (vs ~5-10 minutes aggressive)

**For 23 failed cases (re-run):**
- Expected runtime: **~15-20 minutes per judge**

**Total for all 3 judges (60 failures combined):**
- Expected runtime: **~45-60 minutes total**

## Additional Reliability Features

### 1. Progress Saving
```bash
# If interrupted, resume from last successful evaluation
python judge_openrouter.py \
  failed_cases.jsonl \
  --judges gpt-5 \
  --delay 10 \
  --resume-from exports/progress/gpt5_progress.jsonl
```

### 2. Batching (optional)
```bash
# Run in smaller batches to reduce long-running API sessions
split -l 10 failed_cases.jsonl batch_
for batch in batch_*; do
  python judge_openrouter.py $batch --judges gpt-5 --delay 10
  sleep 60  # 1 minute break between batches
done
```

### 3. Time-of-Day Awareness
```bash
# Run during off-peak hours (less API load)
# 2-6 AM PST typically has better availability
```

## Comparison: Aggressive vs Gentle

| Setting | Aggressive (Current) | Balanced (Proposed) | Gentle (Ultra-safe) |
|---------|---------------------|---------------------|---------------------|
| **Delay** | 0.5s | 2.0s | 10.0s |
| **Retries** | 3 | 5 | 10 |
| **Timeout** | 120s | 180s | 300s |
| **Backoff** | 1s, 2s, 4s | 2s, 4s, 8s, 16s, 32s | 5s, 10s, 20s...120s |
| **Runtime (57 cases)** | ~5-10 min | ~15-20 min | ~40-60 min |
| **Reliability** | ⚠️ 40% failure | ✅ <5% failure | ✅✅ <1% failure |

## Recommendation

**Start with "Gentle" settings for the initial re-run:**
- This ensures we get complete data
- 40-60 minutes is totally acceptable for research
- Can always speed up later if needed

**Then dial back to "Balanced" for future evaluations:**
- Once we confirm gentle settings work
- Faster without sacrificing reliability

## Implementation

I can create an updated script with these gentle settings. Want me to:

1. **Create `judge_openrouter_gentle.py`** with ultra-conservative settings?
2. **Add `--mode gentle|balanced|fast`** flag to existing script?
3. **Just update the defaults** in the current script?

Which approach do you prefer?
