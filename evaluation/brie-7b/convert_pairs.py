#!/usr/bin/env python3
"""Convert the blind 7B A/B (ab_blind.md + ab_key.json) into the judge rig's
JSONL format: one object per prompt with {prompt, baseline_response,
brie_response}. The rig randomizes A/B position internally, so we just supply
the labelled responses here. Prompts come from the original job script."""
import json, re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))

# Prompt text keyed by id, copied from ab_infer_job.py (kept in sync here so
# the converter is self-contained).
PROMPTS = {
    "waiting":     "Write a short meditation on the experience of waiting, in a phenomenological register.",
    "withdrawal":  "What does it mean for a thing to 'withdraw' from us? Reflect briefly but deeply.",
    "dusk-self":   "Compose a short lyrical passage on the dissolution of the self at dusk.",
    "boredom":     "Is boredom a mood that reveals something about Being? Make the case in a few paragraphs.",
    "shadow":      "Write a parable about a person who trades their shadow for certainty.",
    "solitude":    "Reflect on the difference between solitude and loneliness.",
    "nostalgia":   "Describe the texture of nostalgia without using the words 'memory' or 'remember'.",
    "the-face":    "On the ethics of the face: what does another's gaze demand of us?",
    "silence":     "Write the opening of an essay arguing that silence is a form of speech.",
    "naming":      "What is lost when we name something? Answer with both rigor and feeling.",
    "last-museum": "A creative fragment: the last museum on Earth, and its only remaining visitor.",
    "repetition":  "Meditate on repetition — is it a kind of death, or the only path to the new?",
}

def parse_blind(md_path):
    """Return {pid: {'A': text, 'B': text}} parsed from the blind markdown."""
    text = open(md_path).read()
    blocks = re.split(r"\n## Prompt \d+ — `([^`]+)`", text)
    # blocks[0] is the header; then alternating (pid, body)
    out = {}
    for i in range(1, len(blocks), 2):
        pid = blocks[i]
        body = blocks[i + 1]
        # Split the body into Response A and Response B sections.
        m = re.search(r"### Response A\n(.*?)\n### Response B\n(.*)", body, re.S)
        if not m:
            raise ValueError(f"could not parse responses for {pid}")
        a = m.group(1).strip()
        b = m.group(2).strip()
        out[pid] = {"A": a, "B": b}
    return out

def main():
    blind = parse_blind(os.path.join(HERE, "ab_blind.md"))
    key = json.load(open(os.path.join(HERE, "ab_key.json")))
    rows = []
    for pid, ab in blind.items():
        if pid not in key:
            raise ValueError(f"{pid} missing from key")
        if pid not in PROMPTS:
            raise ValueError(f"{pid} missing prompt text")
        # key[pid] maps slot 'A'/'B' -> 'brie'/'base'
        slot_for = {v: k for k, v in key[pid].items()}  # 'brie'->'A', 'base'->'B'
        brie = ab[slot_for["brie"]]
        base = ab[slot_for["base"]]
        rows.append({
            "id": pid,
            "prompt": PROMPTS[pid],
            "baseline_response": base,
            "brie_response": brie,
        })
    out_path = os.path.join(HERE, "pairs_7b.jsonl")
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} pairs -> {out_path}")
    # sanity: lengths
    for r in rows:
        print(f"  {r['id']:12s} base={len(r['baseline_response']):5d}c  brie={len(r['brie_response']):5d}c")

if __name__ == "__main__":
    main()
