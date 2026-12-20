"""Offline, document-agnostic validation of source-anchored structural observations.

No country-, law-, or article-specific rules. Structural signatures are learned
from this document's observed examples, not from executable LLM regexes.
Reclassification never deletes OCR text: it only prevents false chunk boundaries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from structural_recovery import prepare_virtual_lines

VALID_ROLES = {'document_title', 'container', 'container_title', 'primary_unit',
               'subunit', 'definition', 'page_furniture'}
SEPARATORS = (':', '：')


def structural_start(text):
    '''Ignore invisible Unicode format controls only when matching structure.

    The source text and offsets are never changed, and normal visible text
    (including in-word formatting characters) is not rewritten.
    '''
    value = str(text)
    i = 0
    while i < len(value) and (value[i].isspace() or unicodedata.category(value[i]) == 'Cf'):
        i += 1
    return value[i:]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value):
    return ' '.join(str(value).split())


def layout_equal(a, b):
    """Allow whitespace-only OCR/VLM drift; all actual characters must match."""
    return ''.join(str(a).split()) == ''.join(str(b).split())


def ocr_source(folder):
    f = folder / 'ocr_pages_reviewed.jsonl'
    return f if f.is_file() else folder / 'ocr_pages.jsonl'


def lines_and_pages(folder):
    source = ocr_source(folder)
    if not source.is_file():
        raise FileNotFoundError(f'Missing OCR pages: {source}')
    pages = [json.loads(s) for s in source.read_text(encoding='utf-8').splitlines() if s.strip()]
    nums = [int(p['page_number']) for p in pages]
    if not nums or nums != list(range(1, len(nums) + 1)):
        raise ValueError('OCR pages must start at 1 and be consecutive')
    lines = []
    for page in pages:
        for idx, text in enumerate(page['text'].splitlines(), 1):
            if text.strip():
                lines.append({'line_id': f'p{int(page["page_number"]):04d}_l{idx:04d}',
                              'page': int(page['page_number']), 'line_index': idx,
                              'text': text.strip()})
    return source, pages, lines


def split_colon(text):
    """Safe generic separator handling; only enabled for a grounded colon pattern."""
    for sep in SEPARATORS:
        if sep in text:
            left, right = text.split(sep, 1)
            left, right = structural_start(left).strip(), structural_start(right).strip()
            if left and right:
                return left, right
    return None


def common_prefix_token(samples):
    """Infer a boundary cue from >=2 grounded document-native marker examples."""
    tokens = [norm(s).split() for s in samples if norm(s)]
    if len(tokens) < 2:
        return None
    if all(len(t) >= 2 and t[0] == tokens[0][0] for t in tokens):
        return tokens[0][0]
    return None


def subunit_style(events):
    """Discover e.g. an initial single-symbol+separator marker; no Arabic letter list."""
    matches = []
    for ev in events:
        if ev.get('role') != 'subunit':
            continue
        m = re.match(r'^\s*([^\W\d_])\s*([.\-)–])\s*\S', structural_start(ev.get('exact_text', '')), re.UNICODE)
        if m:
            matches.append((m.group(1), m.group(2)))
    if len(matches) < 2:
        return None
    punct = Counter(x[1] for x in matches).most_common(1)[0][0]
    return punct


def is_subunit_start(text, punctuation):
    if not punctuation:
        return False
    return bool(re.match(r'^\s*[^\W\d_]\s*' + re.escape(punctuation) + r'\s*\S', structural_start(text), re.UNICODE))


def list_start(text):
    """An evidenced line-initial list marker; script/language independent.

    Supports Unicode numeric labels (1, 12, ١) and alphabetic labels (A, هـ)
    with punctuation. The horizontal elongation glyph may appear in OCR; it
    is treated as typography, not a legal-domain identifier.
    """
    pattern = r'^\s*((?:[^\W\d_][\u0640]*|[\d]+))\s*([.\-\)\u2010-\u2015])\s*\S'
    cleaned = structural_start(text)
    m = re.match(pattern, cleaned, re.UNICODE)
    if m:
        return m.group(1).replace('\u0640', ''), m.group(2)
    # A digital PDF may emit a reversed punctuation glyph before a letter,
    # immediately followed by an embedded numbered item, e.g. '.B1. text'.
    # Return the alphabetic *candidate*, and let chunking cross-check the
    # mixed-marker hierarchy against surrounding source structure.
    m = re.match(r'^\.\s*([^\W\d_])\s*([\d]+)\s*([.\-\)])\s*\S', cleaned, re.UNICODE)
    if m:
        return m.group(1), '.'
    # A standalone reversed dot followed by a letter can also be a list
    # enumerator. Skip only Unicode format controls *between* dot and letter;
    # use it solely for an existing source-grounded subunit observation.
    if cleaned.startswith('.'):
        after_dot = structural_start(cleaned[1:])
        m = re.match(r'^([^\W\d_])\s+\S', after_dot, re.UNICODE)
        if m:
            return m.group(1), '.'
    return None


def validate(folder: Path) -> dict:
    source, pages, lines = lines_and_pages(folder)
    rawfile = folder / 'structure_events_raw.json'
    if not rawfile.is_file():
        raise FileNotFoundError('Run the structure stage before validating')
    raw = json.loads(rawfile.read_text(encoding='utf-8'))
    if raw.get('schema') != 'document-structure-v2':
        raise ValueError('Unexpected raw structural schema')
    provenance = raw.get('source_manifest', {})
    if provenance.get('ocr_sha256') != sha256(source) or provenance.get('ocr_file') != source.name:
        raise ValueError('Structure output does not match saved OCR revision; rerun the structure stage')
    lines, raw_events, boundary_notes = prepare_virtual_lines(lines, raw.get('events', []))
    by_line = {x['line_id']: x for x in lines}
    positions = {x['line_id']: i for i, x in enumerate(lines)}
    accepted, rejected, warnings = [], [], list(raw.get('warnings', []))
    seen = set()

    # Stage A: mechanical source-grounding (the old validator's main check).
    grounded = []
    for note in boundary_notes:
        warnings.append('Recovered embedded unit heading at '+note['source_line_id']+'; visual review required')
    for index, item in enumerate(raw_events, 1):
        ev = dict(item)
        lid = ev.get('line_id')
        src = by_line.get(lid)
        reasons = []
        if ev.get('role') not in VALID_ROLES: reasons.append('Unsupported role')
        if src is None: reasons.append('Invalid source-line reference')
        elif norm(ev.get('exact_text', '')) != norm(src['text']):
            if layout_equal(ev.get('exact_text', ''), src['text']):
                ev.setdefault('validation_notes', []).append(
                    'OCR line matched after whitespace-only normalization; source text retained')
                ev['exact_text'] = src['text']
            else:
                reasons.append('Exact OCR line mismatch')
        if lid in seen: reasons.append('Duplicate event on source line')
        if ev.get('role') == 'container' and (not isinstance(ev.get('hierarchy_level'), int) or not 1 <= ev['hierarchy_level'] <= 20):
            reasons.append('Invalid container hierarchy level')
        ev['pattern_index'] = None  # No separate pattern-LLM stage or regex catalogue.
        if reasons:
            rejected.append({'event': ev, 'index': index, 'reasons': reasons, 'decision': 'rejected_grounding'})
            continue
        seen.add(lid)
        grounded.append({**ev, 'page': src['page'], 'line_index': src['line_index'],
                         'status': ('inferred_requires_pdf_review'
                                    if ev.get('recovery_evidence') == 'split_from_embedded_heading'
                                    else ev.get('status', 'provisional_unverified_pdf'))})
    grounded.sort(key=lambda e: positions[e['line_id']])

    # Derive repeated heading styles from THIS document's grounded events.
    # These are weak safety hints, never preprogrammed article/chapter names.
    primary_events = [e for e in grounded if e['role'] == 'primary_unit']
    styles = defaultdict(list)
    for e in primary_events:
        styles[e.get('unit_kind') or 'untyped'].append(e['exact_text'])
    prefixes = {kind: common_prefix_token(samples) for kind, samples in styles.items()}
    primary_seen = []
    for ev in primary_events:
        prefix = prefixes.get(ev.get('unit_kind') or 'untyped')
        current = norm(ev['exact_text'])
        style_mismatch = bool(prefix and not (current == prefix or current.startswith(prefix + ' ')))
        prev = primary_seen[-1] if primary_seen else None
        same_id = bool(prev and ev.get('unit_identifier') is not None and
                       ev.get('unit_identifier') == prev.get('unit_identifier') and
                       norm(ev.get('unit_kind')) == norm(prev.get('unit_kind')))
        # When source-derived style or explicit duplicate id contradicts an event,
        # downgrade to ordinary body text; never discard its OCR line.
        if style_mismatch or same_id:
            reason = ('Text violates a repeated, observed unit-heading style'
                      if style_mismatch else 'Duplicate adjacent unit identifier')
            rejected.append({'event': ev, 'reasons': [reason], 'decision': 'downgraded_to_body_text'})
            continue
        accepted.append(ev)
        primary_seen.append(ev)

    # Stage C: respect independent list styles inside each parent scope.
    # A single document can mix "1.", "1-", "A-", "هـ-", etc. A global
    # punctuation signature would silently delete valid nested structure.
    other_events = [e for e in grounded if e['role'] != 'primary_unit']
    def_sample = [e for e in other_events if e['role'] == 'definition']
    colon_style = len(def_sample) >= 2 and all(split_colon(e['exact_text']) for e in def_sample)
    punct = subunit_style(other_events)  # only a weak hint for legacy inference
    for ev in other_events:
        role = ev['role']
        if role == 'definition' and colon_style and not split_colon(ev['exact_text']):
            # Keep an explicitly grounded, visually proposed definition when
            # OCR dropped the delimiter. Never hallucinate a term in chunking.
            ev.setdefault('validation_notes', []).append(
                'Definition separator absent in OCR; label cannot be verified')
        if role == 'subunit':
            marker = list_start(ev['exact_text'])
            if not marker:
                rejected.append({'event': ev,
                    'reasons': ['No line-initial enumerator; likely continuation'],
                    'decision': 'downgraded_to_body_text'})
                continue
            # VLM labels can include marker punctuation; preserve as given.
            ev['observed_list_marker'] = marker[0]
            ev['observed_list_separator'] = marker[1]
        accepted.append(ev)
    accepted.sort(key=lambda e: positions[e['line_id']])

    # Stage D: recover missed definition STARTS using layouts actually observed
    # among grounded definitions in the SAME primary unit. Handle BOTH styles:
    #   'term : definition' and two consecutive lines 'term' / ': definition'.
    # This also works across page/batch boundaries because the flattened OCR is
    # analyzed as ONE continuous source. No language- or document-specific terms.
    inferred = []
    units = [e for e in accepted if e['role'] == 'primary_unit']
    starts = [positions[e['line_id']] for e in units]
    for n, start in enumerate(starts):
        stop = starts[n + 1] if n + 1 < len(starts) else len(lines)
        present_defs = [e for e in accepted if e['role'] == 'definition'
                        and start < positions[e['line_id']] < stop]
        if len(present_defs) < 2:
            continue
        first = min(positions[e['line_id']] for e in present_defs)
        inline_labels, hanging_labels = [], []
        for e in present_defs:
            at = positions[e['line_id']]
            pair = split_colon(e['exact_text'])
            if pair:
                inline_labels.append(pair[0])
            elif at + 1 < len(lines) and re.match(r'^[:：]\s*\S', structural_start(lines[at + 1]['text'])):
                hanging_labels.append(e['exact_text'].strip())
        # Require at least TWO source-anchored examples of an observed style.
        inline_max = max(map(len, inline_labels)) if len(inline_labels) >= 2 else None
        hanging_max = max(map(len, hanging_labels)) if len(hanging_labels) >= 2 else None
        if inline_max is None and hanging_max is None:
            continue
        occupied = {e['line_id'] for e in accepted + inferred}
        for at in range(first + 1, stop):
            src = lines[at]
            if src['line_id'] in occupied:
                continue
            raw_text = src['text'].strip()
            pair = split_colon(raw_text)
            kind, label = None, None
            if pair and inline_max is not None and not list_start(raw_text):
                kind, label = 'inline', pair[0]
                example_max = inline_max
            elif (hanging_max is not None and at + 1 < stop and
                  re.match(r'^[:：]\s*\S', structural_start(lines[at + 1]['text']))):
                kind, label = 'following_line', raw_text
                example_max = hanging_max
            else:
                continue
            # A length gate is derived from this unit's observed definition terms.
            if not label or len(label) > example_max + max(4, example_max // 3):
                continue
            inferred.append({
                'line_id': src['line_id'], 'exact_text': src['text'],
                'role': 'definition', 'unit_identifier': label,
                'unit_kind': None, 'hierarchy_level': None, 'pattern_index': None,
                'scope_start_line_id': None, 'parent_heading_line_id': None,
                'visual_reason': f'Inferred from {kind} definition layout within the same unit',
                'page': src['page'], 'line_index': src['line_index'],
                'status': 'inferred_requires_pdf_review',
                'validation_notes': ['Document-observed definition style; visually review original PDF'],
            })
            occupied.add(src['line_id'])
    # Stage D2: recover omitted subunit starts only inside units that already
    # contain a grounded VLM subunit. Require the punctuation signature learned
    # from the entire document and a true *line-initial* symbol+separator.
    # This prevents inline references like "الفقرة (ج)" from being treated as
    # subunits and avoids inference in entirely unrelated prose units.
    if punct:
        present_primary = [e for e in accepted if e['role'] == 'primary_unit']
        present_primary.sort(key=lambda e: positions[e['line_id']])
        occupied = {e['line_id'] for e in accepted + inferred}
        for i, primary in enumerate(present_primary):
            first = positions[primary['line_id']] + 1
            stop = (positions[present_primary[i+1]['line_id']]
                    if i + 1 < len(present_primary) else len(lines))
            has_grounded_subunit = any(e['role'] == 'subunit' and
                first <= positions[e['line_id']] < stop for e in accepted)
            if not has_grounded_subunit:
                continue
            for src in lines[first:stop]:
                if src['line_id'] in occupied or not is_subunit_start(src['text'], punct):
                    continue
                # The position and punctuation, not an Arabic-specific alphabet,
                # supply the grounded evidence. Still mark it provisional.
                m = re.match(r'^\s*([^\W\d_])\s*' + re.escape(punct), structural_start(src['text']), re.UNICODE)
                if not m:
                    continue
                marker = m.group(1) + punct
                inferred.append({'line_id': src['line_id'], 'exact_text': src['text'],
                                 'role': 'subunit', 'unit_identifier': marker,
                                 'unit_kind': None, 'hierarchy_level': None, 'pattern_index': None,
                                 'scope_start_line_id': None, 'parent_heading_line_id': None,
                                 'visual_reason': 'Inferred from repeated grounded line-initial subunit markers',
                                 'page': src['page'], 'line_index': src['line_index'],
                                 'status': 'inferred_requires_pdf_review',
                                 'validation_notes': ['Inferred subunit start from document-observed style; PDF review required']})
                occupied.add(src['line_id'])
    # Conservative recovery when a VLM omitted EVERY internal event in a unit.
    # Evidence is learned from repeated document-native line layouts; no
    # specific language, law, labels or enumeration letters are required.
    # Every recovered boundary is provisional and needs visual PDF review.
    present_primary = [e for e in accepted if e['role'] == 'primary_unit']
    present_primary.sort(key=lambda e: positions[e['line_id']])
    occupied = {e['line_id'] for e in accepted + inferred}
    for i, primary in enumerate(present_primary):
        start = positions[primary['line_id']] + 1
        stop = (positions[present_primary[i + 1]['line_id']]
                if i + 1 < len(present_primary) else len(lines))
        body = lines[start:stop]
        if not body:
            continue
        detected_in_unit = [e for e in accepted + inferred if
                            start <= positions[e['line_id']] < stop]
        if sum(e['role'] == 'definition' for e in detected_in_unit) < 2:
            # Find repeated short labels followed by a value delimiter; only
            # classify clusters of at least 3 starts with local proximity.
            starts_here = []
            for at in range(start, stop):
                src = lines[at]
                # Include grounded starts in the layout sample, but only
                # infer missing events. Another role blocks the candidate.
                occupied_role = next((e['role'] for e in accepted + inferred
                    if e['line_id'] == src['line_id']), None)
                if occupied_role is not None and occupied_role != 'definition':
                    continue
                pair = split_colon(src['text'])
                if not pair or list_start(src['text']):
                    continue
                lhs, rhs = pair
                if (len(lhs) > 64 or len(lhs.split()) > 8 or
                    len(lhs) > 3 * len(rhs) or
                    lhs[-1:] in '.!?؟؛;' or not rhs.strip()):
                    continue
                starts_here.append((at, lhs))
            clusters = []
            for item in starts_here:
                if not clusters or item[0] - clusters[-1][-1][0] > 4:
                    clusters.append([item])
                else:
                    clusters[-1].append(item)
            for group in clusters:
                if len(group) < 3:
                    continue
                # Label-size constraints come from the cluster itself.
                lengths = sorted(len(label) for _, label in group)
                median = lengths[len(lengths)//2]
                for at, label in group:
                    if len(label) > max(12, median * 3):
                        continue
                    src = lines[at]
                    if src['line_id'] in occupied:
                        continue
                    inferred.append({
                        'line_id': src['line_id'], 'exact_text': src['text'],
                        'role': 'definition', 'unit_identifier': label,
                        'unit_kind': None, 'hierarchy_level': None, 'pattern_index': None,
                        'scope_start_line_id': None, 'parent_heading_line_id': None,
                        'visual_reason': 'Repeated term-value entries observed in this unit',
                        'page': src['page'], 'line_index': src['line_index'],
                        'status': 'inferred_requires_pdf_review',
                        'validation_notes': ['Missing definition events recovered from source-only layout; review PDF'],
                    })
                    occupied.add(src['line_id'])
                warnings.append(f"{primary['line_id']}: Definition-entry starts were omitted by VLM and provisionally inferred; review PDF")
        if sum(e['role'] == 'subunit' for e in detected_in_unit) < 2:
            # A single Unicode letter/number marker followed by a separator
            # at the BEGINNING of a line. Normalize punctuation families only;
            # do not prescribe Arabic/Latin letters or exact marker sequences.
            candidates = []
            for at in range(start, stop):
                src = lines[at]
                occupied_role = next((e['role'] for e in accepted + inferred
                    if e['line_id'] == src['line_id']), None)
                if occupied_role is not None and occupied_role != 'subunit':
                    continue
                m = re.match(r'^\s*([^\W_])\s*([.\-\u0640\u2010-\u2015\)])\s*\S',
                             structural_start(src['text']), re.UNICODE)
                if not m:
                    continue
                sep = m.group(2)
                family = 'dash' if sep in '-\u0640\u2010\u2011\u2012\u2013\u2014\u2015' else sep
                candidates.append((at, m.group(1), family))
            families = Counter(c[2] for c in candidates)
            dominant = families.most_common(1)[0][0] if families else None
            group = [c for c in candidates if c[2] == dominant]
            if dominant is not None and len(group) >= 2 and len({c[1] for c in group}) >= 2:
                for at, marker, _ in group:
                    src = lines[at]
                    if src['line_id'] in occupied:
                        continue
                    inferred.append({
                        'line_id': src['line_id'], 'exact_text': src['text'],
                        'role': 'subunit', 'unit_identifier': marker,
                        'unit_kind': None, 'hierarchy_level': None, 'pattern_index': None,
                        'scope_start_line_id': None, 'parent_heading_line_id': None,
                        'visual_reason': 'Repeated line-initial enumerated starts observed within unit',
                        'page': src['page'], 'line_index': src['line_index'],
                        'status': 'inferred_requires_pdf_review',
                        'validation_notes': ['Missing list starts recovered from repeated source layout; review PDF'],
                    })
                    occupied.add(src['line_id'])
                warnings.append(f"{primary['line_id']}: Internal item starts were omitted by VLM and provisionally inferred; review PDF")

    # Recovery of a missing separator on a line-initial letter enumerator.
    # Learn *successor pairs* from the SAME document (e.g. X. -> Y.), then
    # recover an isolated "Y text" only immediately after a witnessed X
    # item in the same primary unit. Never hardcode an alphabet or language.
    observed = sorted([e for e in accepted + inferred if e['role'] in
                       ('subunit', 'primary_unit')], key=lambda e: positions[e['line_id']])
    transitions = Counter()
    last_letter = None
    for ev in observed:
        if ev['role'] == 'primary_unit':
            last_letter = None
            continue
        marker = list_start(ev['exact_text'])
        if not marker or not marker[0].isalpha():
            continue
        symbol = marker[0]
        if last_letter is not None and symbol != last_letter:
            transitions[(last_letter, symbol)] += 1
        last_letter = symbol
    occupied = {e['line_id'] for e in accepted + inferred}
    primaries = sorted([e for e in accepted if e['role'] == 'primary_unit'],
                       key=lambda e: positions[e['line_id']])
    for index, primary in enumerate(primaries):
        first = positions[primary['line_id']] + 1
        stop = positions[primaries[index + 1]['line_id']] if index + 1 < len(primaries) else len(lines)
        prev_alpha = None
        existing = {e['line_id']: e for e in accepted + inferred
                    if first <= positions[e['line_id']] < stop}
        for src in lines[first:stop]:
            known = existing.get(src['line_id'])
            if known:
                if known['role'] == 'subunit':
                    m = list_start(src['text'])
                    if m and m[0].isalpha():
                        prev_alpha = m[0]
                continue
            if prev_alpha is None or src['line_id'] in occupied:
                continue
            m = re.match(r'^\s*([^\W\d_])\s+\S', src['text'], re.UNICODE)
            if not m or transitions[(prev_alpha, m.group(1))] < 3:
                continue
            # A separate paragraph / page boundary is independent evidence;
            # no guessing letter prefixes within uninterrupted body prose.
            at = positions[src['line_id']]
            before = lines[at-1] if at else None
            paragraph_break = (before is not None and
                (src['page'] != before['page'] or
                 src['line_index'] > before['line_index'] + 1))
            if not paragraph_break:
                continue
            event = {'line_id': src['line_id'], 'exact_text': src['text'],
                'role': 'subunit', 'unit_identifier': m.group(1),
                'unit_kind': None, 'hierarchy_level': None,
                'pattern_index': None, 'parent_heading_line_id': None,
                'scope_start_line_id': None, 'page': src['page'],
                'line_index': src['line_index'],
                'visual_reason': 'Missing marker separator inferred from document-native enumerator transitions',
                'status': 'inferred_requires_pdf_review',
                'validation_notes': ['No separator after list label in OCR; review original PDF']}
            inferred.append(event)
            occupied.add(src['line_id'])
            prev_alpha = m.group(1)
            warnings.append(f"{primary['line_id']}: Recovered missing item separator on {src['line_id']}; review PDF")

    accepted.extend(inferred)
    accepted.sort(key=lambda e: positions[e['line_id']])

    # Generic VLM role-mismatch recovery: an orphan container_title may really
    # be a new container heading. Only reclassify it when its leading heading
    # token matches an EARLIER grounded container's source text, while the rest
    # differs. This is derived from the document, NOT from a fixed 'chapter' word.
    promoted = []
    for ev in accepted:
        if ev['role'] != 'container_title' or ev.get('parent_heading_line_id'):
            continue
        words = norm(ev['exact_text']).split()
        if len(words) < 2:
            continue
        earlier_containers = [c for c in accepted if c['role'] == 'container'
                              and positions[c['line_id']] < positions[ev['line_id']]]
        matches = [c for c in earlier_containers
                   if len(norm(c['exact_text']).split()) >= 2
                   and norm(c['exact_text']).split()[0] == words[0]
                   and norm(c['exact_text']) != norm(ev['exact_text'])
                   and abs(len(norm(c['exact_text']).split()) - len(words)) <= 1]
        if not matches:
            continue
        exemplar = matches[-1]
        ev['role'] = 'container'
        ev['hierarchy_level'] = exemplar['hierarchy_level']
        ev['scope_start_line_id'] = None  # never trust a self-referential link
        ev['parent_heading_line_id'] = None
        ev['status'] = 'inferred_requires_pdf_review'
        ev.setdefault('validation_notes', []).append(
            'Promoted from orphan title using repeated source-observed container heading style')
        promoted.append(ev)
        warnings.append(f"{ev['line_id']}: Possible new container inferred from document heading style; review PDF")

    # Attach a subsequent unlinked title ONLY when it directly follows the
    # most recent container with no intervening OCR content. Works across pages.
    structural_ids = {e['line_id'] for e in accepted if e['role'] in
                      ('container', 'container_title', 'document_title', 'page_furniture')}
    for ev in accepted:
        if ev['role'] != 'container_title' or ev.get('parent_heading_line_id'):
            continue
        before = [c for c in accepted if c['role'] == 'container'
                  and positions[c['line_id']] < positions[ev['line_id']]]
        if not before:
            continue
        near = before[-1]
        between = lines[positions[near['line_id']] + 1:positions[ev['line_id']]]
        if all(line['line_id'] in structural_ids for line in between):
            ev['parent_heading_line_id'] = near['line_id']
            ev['status'] = 'inferred_requires_pdf_review'
            ev.setdefault('validation_notes', []).append(
                'Nearest source-grounded container; no intervening body text')
            warnings.append(f"{ev['line_id']}: Adjacent container title associated provisionally; review PDF")

    # Stage E: links. Unused schema fields on the wrong role are ignored quietly;
    # they are not errors in the source document. Source evidence is preserved.
    valid_by_id = {e['line_id']: e for e in accepted}
    for ev in accepted:
        role = ev['role']
        if role == 'container':
            scope = ev.get('scope_start_line_id')
            if scope:
                anchor = valid_by_id.get(scope)
                between = lines[positions[scope]+1:positions[ev['line_id']]] if scope in positions else []
                allowed = {x['line_id'] for x in accepted if x['role'] in ('container_title', 'document_title', 'page_furniture')}
                if not anchor or anchor['role'] != 'primary_unit' or positions[scope] > positions[ev['line_id']] or any(x['line_id'] not in allowed for x in between):
                    ev['scope_start_line_id'] = None
                    warnings.append(f'{ev["line_id"]}: Invalid retrospective scope evidence; omitted')
                else:
                    ev.setdefault('validation_notes', []).append('Retrospective container scope remains provisional pending PDF review')
                    warnings.append(f'{ev["line_id"]}: Retrospective container scope is unverified')
            ev['parent_heading_line_id'] = None
        elif role == 'container_title':
            parent = valid_by_id.get(ev.get('parent_heading_line_id'))
            if not parent or parent['role'] != 'container':
                ev['parent_heading_line_id'] = None
                warnings.append(f'{ev["line_id"]}: Unresolved container title association')
            ev['scope_start_line_id'] = None
        elif role in ('subunit', 'definition'):
            # Keep the model's parent link ONLY if it refers to an earlier,
            # accepted structural node inside the same primary unit.
            parent_id = ev.get('parent_heading_line_id')
            parent = valid_by_id.get(parent_id)
            prior_primary = [u for u in accepted if u['role'] == 'primary_unit'
                and positions[u['line_id']] < positions[ev['line_id']]]
            current_unit = prior_primary[-1] if prior_primary else None
            valid_parent = (parent is not None and current_unit is not None
                and parent['role'] in ('primary_unit', 'definition', 'subunit')
                and positions[current_unit['line_id']] <= positions[parent_id] < positions[ev['line_id']]
                and (role != 'definition' or parent['role'] == 'primary_unit'))
            if not valid_parent:
                if parent_id:
                    ev.setdefault('validation_notes', []).append(
                        'Unverified parent link discarded; chunker will apply conservative fallback')
                ev['parent_heading_line_id'] = None
            ev['scope_start_line_id'] = None
        else:
            ev['parent_heading_line_id'] = None
            ev['scope_start_line_id'] = None
        if role == 'page_furniture':
            ev.setdefault('validation_notes', []).append('Preserved in source text until manual review')

    grouped = defaultdict(list)
    for ev in accepted:
        grouped[(ev['role'], ev.get('pattern_index'))].append(ev)
    config = [{'role': role, 'observed_count': len(group),
               'examples': [{'line_id': e['line_id'], 'exact_text': e['exact_text']}
                            for e in group[:6]],
               'repeated_initial_token': (common_prefix_token([e['exact_text'] for e in group])
                                          if role in ('primary_unit', 'container') else None),
               'repeated_item_separator': punct if role == 'subunit' else None,
               'verification': 'OCR_grounded_or_inferred_pending_PDF'}
              for (role, pi), group in grouped.items()]
    report = {'schema': 'document-structure-validated-v2',
              'scope': 'OCR grounded structure; visually and legally UNVERIFIED',
              'ocr_input_file': source.name, 'ocr_input_sha256': sha256(source),
              'structure_raw_sha256': sha256(rawfile),
              'pages_checked': len(pages), 'raw_event_count': len(raw.get('events', [])),
              'source_recovery': boundary_notes,
              'accepted_event_count': len(accepted), 'rejected_event_count': len(rejected),
              'inferred_event_count': len(inferred) + sum(
                  note['evidence'] == 'repeated_heading_template_and_neighbor_sequence'
                  for note in boundary_notes), 'reclassified_event_count': len(promoted),
              'instance_counts': dict(Counter(e['role'] for e in accepted)),
              'observed_patterns': config, 'candidate_instances': accepted,
              'rejections': rejected, 'warnings': warnings,
              'manual_pdf_verified': False}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    out = ap.parse_args().out
    report = validate(out)
    (out / 'validated_structure.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Validated:', report['accepted_event_count'], '| downgraded/rejected:', report['rejected_event_count'],
          '| inferred:', report['inferred_event_count'])
    print('Roles:', report['instance_counts'])
    print('Ready for deterministic chunking (no API calls)')

if __name__ == '__main__':
    main()

