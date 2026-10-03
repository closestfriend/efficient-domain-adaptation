#!/usr/bin/env python3
import os
import re
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        return path.read_text(encoding='utf-8', errors='ignore')


def write_jsonl(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_obsidian_markup(text: str) -> str:
    # Remove Obsidian wikilinks [[...]] but keep text
    text = re.sub(r"\[\[([^\]|]+)\|?[^\]]*\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # Drop common tag lines
    text = re.sub(r"^\*\*Tags\*\*:[^\n]*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\*\*Related\*\*:[^\n]*\n", "", text, flags=re.MULTILINE)
    return text.strip()


def parse_conversations_dump(content: str) -> List[Dict]:
    """
    Parse files like shortcut_for_text_dump.txt and shortcut_outputs_*.md
    Heuristics:
    - Prompt starts after a line containing the emoji/user marker (🧑 or lines starting with 'Human'/'User:').
    - Assistant variants are indicated by a single capital letter (A, B, C...) on its own line.
    Returns SFT-style records with single-turn messages.
    """
    rows = []
    # Normalize line endings
    lines = content.replace('\r\n', '\n').replace('\r', '\n').split('\n')

    i = 0
    while i < len(lines):
        # Seek a prompt start
        if (
            lines[i].strip().startswith('🧑')
            or re.match(r"^\s*Human\s*$", lines[i])
            or re.match(r"^\s*User:\s*", lines[i])
        ):
            # Collect prompt lines until we hit a variant marker (A/B/C...) or EOF
            prompt_buf = []
            # If the current line is just the label, skip to the actual text
            if lines[i].strip().startswith('🧑') or re.match(r"^\s*Human\s*$", lines[i]):
                i += 1
            # Aggregate prompt
            while i < len(lines) and not re.match(r"^[A-Z]$", lines[i].strip()):
                prompt_buf.append(lines[i])
                i += 1
            # Now collect assistant variants
            variants = []
            while i < len(lines) and re.match(r"^[A-Z]$", lines[i].strip()):
                current_label = lines[i].strip()
                i += 1
                buf = []
                while i < len(lines) and not re.match(r"^[A-Z]$", lines[i].strip()):
                    # Stop if we hit a new prompt marker
                    if lines[i].strip().startswith('🧑') or re.match(r"^\s*Human\s*$", lines[i]) or re.match(r"^\s*User:\s*", lines[i]):
                        break
                    buf.append(lines[i])
                    i += 1
                variants.append((current_label, '\n'.join(buf).strip()))
            prompt = clean_obsidian_markup('\n'.join(prompt_buf).strip())
            for label, answer in variants:
                if prompt and answer:
                    rows.append({
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": answer},
                        ],
                        "meta": {"source_type": "conversations_dump", "variant": label},
                    })
            continue
        i += 1
    return rows


RR_USER_RE = re.compile(r"^User Prompt \(Turn\s*([0-9]+)\)\s*$", re.IGNORECASE)
RR_ASSIST_RE = re.compile(r"^Assistant Responses \(Turn\s*([0-9]+)\)\s*$", re.IGNORECASE)
RR_RESPONSE_HEAD_RE = re.compile(r"^Response\s+([A-Z])[\w\s]*$", re.IGNORECASE)


def parse_rr_markdowns(content: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Parse R&R-style files with blocks:
      User Prompt (Turn n)
      ...
      Assistant Responses (Turn n)
      Response A
      ... [maybe 'Rated better' marker]
      Response B
      ...
    Returns (sft_rows, pref_rows)
    """
    sft_rows: List[Dict] = []
    pref_rows: List[Dict] = []
    lines = content.replace('\r\n', '\n').replace('\r', '\n').split('\n')

    idx = 0
    current_turn = None
    current_prompt_lines: List[str] = []
    # Map label->(text, rated_better)
    current_responses: Dict[str, Tuple[str, bool]] = {}

    def flush_turn():
        nonlocal sft_rows, pref_rows, current_prompt_lines, current_responses, current_turn
        prompt = clean_obsidian_markup('\n'.join(current_prompt_lines).strip())
        if not prompt:
            current_prompt_lines = []
            current_responses = {}
            current_turn = None
            return
        # SFT: add each response as an example
        for label, (text, better) in current_responses.items():
            text = text.strip()
            if text:
                sft_rows.append({
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": text},
                    ],
                    "meta": {"source_type": "rr_markdown", "turn": current_turn, "variant": label, "rated_better": better},
                })
        # Preference: if exactly one 'better' exists, pair it against others
        winners = [l for l, (_, b) in current_responses.items() if b]
        if len(winners) == 1 and len(current_responses) > 1:
            chosen_label = winners[0]
            chosen_text = current_responses[chosen_label][0]
            for label, (text, _) in current_responses.items():
                if label == chosen_label:
                    continue
                pref_rows.append({
                    "prompt": [
                        {"role": "user", "content": prompt}
                    ],
                    "chosen": chosen_text.strip(),
                    "rejected": text.strip(),
                    "meta": {"source_type": "rr_markdown", "turn": current_turn, "pair": f"{chosen_label}_vs_{label}"},
                })

        # reset
        current_prompt_lines = []
        current_responses = {}
        current_turn = None

    # State: 0 outside, 1 in user, 2 in assistant list, 3 in a response
    state = 0
    current_response_label: Optional[str] = None
    current_response_lines: List[str] = []
    current_response_better = False

    def finish_response():
        nonlocal current_response_label, current_response_lines, current_response_better, current_responses
        if current_response_label is not None:
            current_responses[current_response_label] = ('\n'.join(current_response_lines).strip(), current_response_better)
        current_response_label = None
        current_response_lines = []
        current_response_better = False

    while idx < len(lines):
        line = lines[idx].rstrip('\n')

        # Headings
        m_user = RR_USER_RE.match(line.strip())
        m_assist = RR_ASSIST_RE.match(line.strip())
        m_resp = RR_RESPONSE_HEAD_RE.match(line.strip())

        if m_user:
            # Starting new turn; flush previous if any
            finish_response()
            flush_turn()
            current_turn = int(m_user.group(1))
            state = 1
            idx += 1
            continue
        if m_assist:
            # Staff assistant section start
            finish_response()
            state = 2
            idx += 1
            continue
        if m_resp and state in (2, 3):
            # Start new response, finish previous first
            finish_response()
            current_response_label = m_resp.group(1).upper()
            state = 3
            idx += 1
            continue

        # Content accumulation based on state
        if state == 1:
            current_prompt_lines.append(line)
        elif state == 3:
            # Detect a 'Rated better' line near the response body
            if re.match(r"^\s*Rated better\s*$", line, re.IGNORECASE):
                current_response_better = True
            else:
                current_response_lines.append(line)
        else:
            # ignore other lines
            pass

        idx += 1

    # Flush tail
    finish_response()
    flush_turn()
    return sft_rows, pref_rows


def extract_system_prompts(content: str) -> List[str]:
    rows = []
    # Find 'system_prompt: |' and capture indented block
    pattern = re.compile(r"^system_prompt:\s*\|\s*$", re.MULTILINE)
    for m in pattern.finditer(content):
        start = m.end()
        # capture following indented lines
        block_lines = []
        for line in content[start:].splitlines():
            if line.strip() == "":
                # allow blank lines inside block
                block_lines.append(line)
                continue
            if re.match(r"^\s", line):
                block_lines.append(line)
            else:
                break
        # dedent
        if block_lines:
            # Determine minimal indent of non-empty lines
            non_empty = [len(re.match(r"^\s*", l).group(0)) for l in block_lines if l.strip()]
            indent = min(non_empty) if non_empty else 0
            dedented = "\n".join([l[indent:] if len(l) >= indent else l for l in block_lines]).strip()
            if dedented:
                rows.append(dedented)
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Convert Obsidian vault + conversations dumps to SFT and preference JSONL")
    ap.add_argument('--vault', type=str, default='.', help='Path to vault root (default: current directory)')
    ap.add_argument('--conversations', type=str, default=None, help='Path to external conversations directory (optional)')
    ap.add_argument('--outdir', type=str, default='exports', help='Output directory for JSONL files')
    args = ap.parse_args()

    vault = Path(args.vault)
    outdir = Path(args.outdir)

    sft_rows: List[Dict] = []
    pref_rows: List[Dict] = []
    sys_rows: List[Dict] = []
    safety_rows: List[Dict] = []

    # 1) Parse conversations folder if provided
    if args.conversations:
        conv_dir = Path(args.conversations)
        if conv_dir.is_dir():
            for p in sorted(conv_dir.glob('**/*')):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in {'.md', '.txt', '.jsonl', '.json'}:
                    continue
                content = read_text(p)
                rows = parse_conversations_dump(content)
                for r in rows:
                    r.setdefault('meta', {})
                    r['meta'].update({'source': str(p.relative_to(conv_dir))})
                sft_rows.extend(rows)

    # 2) Parse R&R style markdowns in 2025/
    rr_candidates = list(vault.glob('2025/R&R*.md'))
    for p in rr_candidates:
        content = read_text(p)
        s_rows, pr_rows = parse_rr_markdowns(content)
        for r in s_rows:
            r.setdefault('meta', {})
            r['meta'].update({'source': str(p)})
        for r in pr_rows:
            r.setdefault('meta', {})
            r['meta'].update({'source': str(p)})
        sft_rows.extend(s_rows)
        pref_rows.extend(pr_rows)

    # 3) Extract system prompts
    for p in vault.glob('2025/**/*.md'):
        content = read_text(p)
        for sys in extract_system_prompts(content):
            sys_rows.append({
                'messages': [
                    {'role': 'system', 'content': sys}
                ],
                'meta': {'source': str(p)}
            })

    # 4) Safety: collect prompts under AI_Safety_Evaluation (as separate set)
    safety_dir = vault / 'AI_Safety_Evaluation'
    if safety_dir.is_dir():
        for p in safety_dir.glob('**/*.md'):
            content = clean_obsidian_markup(read_text(p))
            # Add as user-only prompt examples labeled should_refuse
            if content:
                safety_rows.append({
                    'messages': [{'role': 'user', 'content': content[:4000]}],
                    'meta': {'source': str(p), 'should_refuse': True}
                })

    # Write outputs
    write_jsonl(outdir / 'sft.jsonl', sft_rows)
    write_jsonl(outdir / 'prefs.jsonl', pref_rows)
    write_jsonl(outdir / 'system_prompts.jsonl', sys_rows)
    write_jsonl(outdir / 'safety.jsonl', safety_rows)

    summary = {
        'sft_examples': len(sft_rows),
        'pref_pairs': len(pref_rows),
        'system_prompts': len(sys_rows),
        'safety_prompts': len(safety_rows),
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()

