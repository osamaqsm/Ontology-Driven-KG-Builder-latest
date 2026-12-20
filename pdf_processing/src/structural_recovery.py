
"""Source-preserving, document-learned recovery of OCR-collapsed unit headings.

Works on OCR lines and raw VLM observations. No language-specific law title,
article number, chapter vocabulary, or model-specific corrections.
Splits only when a repeated primary-heading template and nearby numbered units
support the boundary. Original OCR is never modified. The virtual source
fragments point to the original line plus character offsets.
"""
from __future__ import annotations

from collections import Counter
import re


def _unit_num(value):
    s = str(value or '').translate(str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789'))
    return int(s) if s.isdecimal() else None


def _patterns(events):
    counter = Counter()
    for ev in events:
        if ev.get('role') != 'primary_unit' or _unit_num(ev.get('unit_identifier')) is None:
            continue
        line = ev.get('exact_text', '').strip()
        # Learn the standalone prefix + number; exclude titles embedded in prose.
        m = re.fullmatch(r'([^\d\n]{2,65}?)\s+([0-9٠-٩۰-۹]+)\s*[:：]?\s*', line)
        if m and not re.search(r'[.!?؟؛]', m.group(1)):
            counter[' '.join(m.group(1).split())] += 1
    return [prefix for prefix, count in counter.items() if count >= 3]


def prepare_virtual_lines(lines, raw_events):
    """Return (source fragments, remapped events, recovery messages).

    Assumes every OCR line has line_id, text, page and line_index. A split
    retains the left fragment's original id and uses `__part2` for the right.
    The original character offsets are exposed in every fragment.
    """
    events = [dict(e) for e in raw_events]
    patterns = _patterns(events)
    if not patterns:
        return [dict(x, source_line_id=x['line_id'], char_start=0,
                     char_end=len(x['text'])) for x in lines], events, []
    primary = [e for e in events if e.get('role') == 'primary_unit'
               and _unit_num(e.get('unit_identifier')) is not None]
    positions = {x['line_id']: i for i, x in enumerate(lines)}
    anchors = sorted((positions[e['line_id']], _unit_num(e['unit_identifier']))
                     for e in primary if e.get('line_id') in positions)
    replacements = {}
    notes = []
    kind = Counter(e.get('unit_kind') or 'article' for e in primary).most_common(1)[0][0]
    for idx, row in enumerate(lines):
        text = row['text']
        for prefix in patterns:
            # The heading must be at the *end* and preceded by sentence-ending
            # punctuation. Plain cross-references within sentences are ignored.
            escaped = r'\s+'.join(re.escape(token) for token in prefix.split())
            pattern = r'(?<!\w)(' + escaped + r'\s+[0-9٠-٩۰-۹]+\s*[:：]?)\s*$'
            matches = list(re.finditer(pattern, text))
            if not matches:
                continue
            match = matches[-1]
            left = text[:match.start()].rstrip()
            if not left:
                continue
            ends_with_punctuation = bool(re.search(r'[.!?؟؛:]\s*$', left))
            # Some digital PDFs emit final punctuation *before* the last
            # source word in a bidi run (e.g. '.section Section 79'). That
            # alternative is only admissible with a corroborating unit-number
            # gap and the repeated heading prefix from this same document.
            punctuation_preceding_prefix = bool(re.search(
                r'[.!?؟؛:]\s*' + escaped + r'\s*$', left))
            last_num = re.search(r'[0-9٠-٩۰-۹]+', match.group(1))
            if not last_num:
                continue
            number = _unit_num(last_num.group(0))
            preceding = [n for pos,n in anchors if pos < idx]
            following = [n for pos,n in anchors if pos > idx]
            here = any(pos == idx and n == number for pos,n in anchors)
            # No unsupported inference from a coincidental cited number.
            sequence = (preceding and following and
                        preceding[-1] + 1 == number == following[0] - 1)
            if not (here or sequence):
                continue
            # Digital-PDF bidi positioning sometimes moves the final full stop
            # *one source token left*, e.g. "... interest.worker Section 62".
            # That does NOT make a body-text citation a heading. Require all
            # three independent signals: observed VLM unit on this exact line,
            # matching preceding/following numbered units, and an observed
            # punctuation mark immediately before a single final source token.
            # Never move punctuation, rewrite OCR, or infer a missing word.
            displaced_final_punctuation = bool(re.search(
                r'[.!?؟؛:]\s*[^\s.!?؟؛:]{1,32}\s*$', left))
            strong_displaced_boundary = bool(
                here and sequence and displaced_final_punctuation)
            if not (ends_with_punctuation or
                    (sequence and punctuation_preceding_prefix) or
                    strong_displaced_boundary):
                continue
            suffix_id = row['line_id'] + '__part2'
            replacements[row['line_id']] = (left, match.group(1).strip(),
                                             match.start(), suffix_id, number)
            notes.append({'type': 'embedded_unit_boundary_recovered',
                          'source_line_id': row['line_id'],
                          'new_heading_line_id': suffix_id,
                          'character_offset': match.start(),
                          'identifier': number,
                          'evidence': ('vlm_neighbor_sequence_and_bidi_displaced_punctuation'
                                       if strong_displaced_boundary else
                                       ('vlm_plus_repeated_heading_template' if here
                                       else 'repeated_heading_template_and_neighbor_sequence')),
                          'status': 'inferred_requires_pdf_review'})
            break
    output = []
    for row in lines:
        rid = row['line_id']
        if rid not in replacements:
            output.append(dict(row, source_line_id=rid, char_start=0,
                               char_end=len(row['text'])))
            continue
        left, right, offset, new_id, number = replacements[rid]
        output.append(dict(row, text=left, source_line_id=rid,
                           char_start=0, char_end=len(left)))
        output.append(dict(row, line_id=new_id, text=right,
                           source_line_id=rid, char_start=offset,
                           char_end=offset+len(right)))
        found = False
        for event in events:
            if event.get('line_id') == rid and event.get('role') == 'primary_unit' and \
               _unit_num(event.get('unit_identifier')) == number:
                event['line_id'] = new_id
                event['exact_text'] = right
                event['recovery_evidence'] = 'split_from_embedded_heading'
                found = True
        if not found:
            events.append({'line_id': new_id, 'role': 'primary_unit',
                           'exact_text': right, 'unit_identifier': str(number),
                           'unit_kind': kind, 'hierarchy_level': None,
                           'parent_heading_line_id': None,
                           'scope_start_line_id': None,
                           'recovery_evidence': 'split_from_embedded_heading',
                           'status': 'inferred_requires_pdf_review'})
        # Other VLM events refer to the pre-heading prefix, not the suffix.
        for event in events:
            if event.get('line_id') == rid:
                event['exact_text'] = left
                event['recovery_evidence'] = 'preserved_prefix_of_embedded_heading'
    return output, events, notes
