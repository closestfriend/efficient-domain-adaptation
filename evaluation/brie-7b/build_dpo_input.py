#!/usr/bin/env python3
"""Build judge input JSONL for the held-out 3B DPO-vs-SFT A/B.

Maps SFT -> baseline_response, DPO -> brie_response, so the judge harness's
"brie wins" == DPO wins, "baseline wins" == SFT wins.
Responses are recovered from ab_dpo_blind.md using ab_dpo_key.json.
"""
import json, re, os

HERE = os.path.dirname(os.path.abspath(__file__))
blind = open(os.path.join(HERE, "ab_dpo_blind.md")).read()
key = json.load(open(os.path.join(HERE, "ab_dpo_key.json")))

# canonical prompt text (from ab_dpo_job.py)
PROMPTS = {
    "seen-watched": "Write a meditation on the difference between being seen and being watched.",
    "forgetting": "Is forgetting a failure of the mind, or a mercy? Reflect.",
    "sound-silence": "Compose a brief lyric on the moment a sound becomes silence.",
    "threshold": "What does a threshold ask of the one who crosses it?",
    "cartographer": "Write a parable about a cartographer who maps a country that keeps moving.",
    "false-home": "On homesickness for a place that never existed.",
    "unsent-letter": "Describe the weight of an unanswered letter.",
    "self-verb": "Is the self a noun or a verb? Argue with both rigor and feeling.",
    "clockmaker": "Write the closing lines of a story about a clockmaker who fears mornings.",
    "stillness": "What is the difference between stillness and paralysis?",
}

# split into per-prompt blocks
blocks = re.split(r"\n## Prompt \d+ — `([^`]+)`", blind)
# blocks[0] is the header; then alternating (pid, body)
pairs = {}
for i in range(1, len(blocks), 2):
    pid = blocks[i]
    body = blocks[i + 1]
    m = re.search(r"### Response A\s*\n(.*?)\n### Response B\s*\n(.*)", body, re.S)
    if not m:
        raise SystemExit(f"could not parse responses for {pid}")
    a = m.group(1).strip()
    b = m.group(2).strip()
    pairs[pid] = {"A": a, "B": b}

rows = []
for pid, prompt in PROMPTS.items():
    k = key[pid]            # {"A": "dpo"/"sft", "B": ...}
    resp = pairs[pid]
    sft = resp["A"] if k["A"] == "sft" else resp["B"]
    dpo = resp["A"] if k["A"] == "dpo" else resp["B"]
    rows.append({
        "id": pid,
        "prompt": prompt,
        "baseline_response": sft,   # SFT
        "brie_response": dpo,       # DPO
        "_mapping": "baseline=SFT, brie=DPO",
    })

out = os.path.join(HERE, "dpo_vs_sft_3b.jsonl")
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} pairs -> {out}")
for r in rows:
    print(f"  {r['id']}: SFT={len(r['baseline_response'])}c  DPO={len(r['brie_response'])}c")
