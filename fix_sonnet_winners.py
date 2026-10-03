#!/usr/bin/env python3
import json

def parse_winner(judgment_text: str) -> str:
    # Strip markdown code fences
    text = judgment_text.strip()
    if text.startswith('```json'):
        text = text[7:]
    if text.startswith('```'):
        text = text[3:]
    if text.endswith('```'):
        text = text[:-3]
    text = text.strip()

    # Try JSON parsing
    try:
        data = json.loads(text)
        winner = data.get('winner', data.get('answer', '')).upper()
        if winner == 'A':
            return 'baseline'
        elif winner == 'B':
            return 'brie'
        elif winner == 'TIE':
            return 'tie'
    except:
        pass
    return 'unknown'

with open('exports/failed_cases_sonnet_4_5_judged_anthropic_claude_sonnet_4_5_20250929_20260214_042249.jsonl') as f:
    data = [json.loads(line) for line in f]

fixed = 0
for entry in data:
    old_winner = entry.get('winner')
    new_winner = parse_winner(entry['judgment'])
    if old_winner != new_winner:
        print(f'Fixed: {old_winner} -> {new_winner}')
        entry['winner'] = new_winner
        fixed += 1

# Save fixed version
with open('exports/failed_cases_sonnet_4_5_judged_anthropic_claude_sonnet_4_5_20250929_20260214_042249.jsonl', 'w') as f:
    for entry in data:
        f.write(json.dumps(entry) + '\n')

# Calculate new stats
baseline_wins = sum(1 for d in data if d.get('winner') == 'baseline')
brie_wins = sum(1 for d in data if d.get('winner') == 'brie')
ties = sum(1 for d in data if d.get('winner') == 'tie')
unknown = sum(1 for d in data if d.get('winner') == 'unknown')

print(f'\n{fixed} cases fixed!')
print(f'\nNew stats:')
print(f'Baseline: {baseline_wins} ({baseline_wins/len(data)*100:.1f}%)')
print(f'Brie: {brie_wins} ({brie_wins/len(data)*100:.1f}%)')
print(f'Ties: {ties}')
print(f'Unknown: {unknown} ({unknown/len(data)*100:.1f}%)')
