"""Generic document chunker driven ONLY by validated structural observations.

No articles, chapters, country-specific numbers, or specific heading words are
assumed. The source VLM events determine actual unit boundaries and hierarchy.
No API calls. Output is draft, not legally certified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from generate_article_report import generate_report
from structural_recovery import prepare_virtual_lines

DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789')


def structural_start(text):
    '''Strip only leading invisible format controls for structural matching.'''
    value = str(text)
    i = 0
    while i < len(value) and (value[i].isspace() or unicodedata.category(value[i]) == 'Cf'):
        i += 1
    return value[i:]


def parse_compound_enumerator(text):
    """Return a source-visible (letter, numeral, character offset) pair.

    The two components must each have their own punctuation evidence:
    ``A. 1. text`` or the visually reversed ``.A1. text``. A bare
    alphanumeric identifier such as ``A12`` is *not* split. This function
    is Unicode- and document-agnostic; it never rewrites source text.
    """
    cleaned = structural_start(text)
    invisible_prefix_len = len(str(text)) - len(cleaned)
    forms = (
        r'^\.\s*([^\W\d_])[\u0640]*\s*([\d]+)\s*[.\-\)\u2010-\u2015]\s+\S',
        r'^([^\W\d_])[\u0640]*\s*[.\-\)\u2010-\u2015]\s*([\d]+)\s*[.\-\)\u2010-\u2015]\s+\S',
    )
    for form in forms:
        match = re.match(form, cleaned, re.UNICODE)
        if match:
            return match.group(1), match.group(2), invisible_prefix_len + match.start(2)
    return None


def ends_in_list_introducer(text):
    """A colon on the last source line is stronger than a VLM level guess."""
    text = str(text).rstrip()
    while text and unicodedata.category(text[-1]) == 'Cf':
        text = text[:-1].rstrip()
    return text.endswith((':', '：'))


def hash_file(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def source_file(out):
    f = out / 'ocr_pages_reviewed.jsonl'
    return f if f.is_file() else out / 'ocr_pages.jsonl'


def flatten(pages):
    result = []
    for page in pages:
        n = int(page['page_number'])
        for i, line in enumerate(page['text'].splitlines(), 1):
            if line.strip():
                result.append({'line_id': f'p{n:04d}_l{i:04d}',
                               'page': n, 'line_index': i, 'text': line.strip()})
    return result


def make_spans(lines):
    pages = {}
    for x in lines:
        pages.setdefault(x['page'], []).append(x['line_index'])
    return [{'page': page, 'start_line': min(indices), 'end_line': max(indices)}
            for page, indices in sorted(pages.items())]


def unit_number(identifier):
    if identifier is None: return None
    s = str(identifier).strip().translate(DIGITS)
    if s.isdecimal():
        return int(s)
    # VLMs sometimes supply "Article 3" rather than a bare "3". Support
    # a single, terminal numeral without guessing amid compound identifiers.
    numbers = re.findall(r'\d+', s)
    if len(numbers) == 1 and re.search(r'\d+\s*$', s):
        return int(numbers[0])
    return None


def page_furniture_candidates(lines, events):
    """Identify repeated, short margin-only lines; no brand/date/title lexicon.

    This is a FALLBACK for missing VLM page_furniture annotations. Repeated
    source text at page edges is evidence; legal content is left untouched if
    this evidence is absent. The OCR JSONL is never rewritten.
    """
    marked = {e['line_id'] for e in events if e['role'] == 'page_furniture'}
    protected = {e['line_id'] for e in events if e['role'] != 'page_furniture'}
    per_page = {}
    for line in lines:
        per_page.setdefault(line['page'], []).append(line)
    if len(per_page) < 2:
        return marked
    from collections import defaultdict
    seen = defaultdict(set)
    page_edges = {}
    for page, contents in per_page.items():
        # Only short text in the very first/last lines can be called furniture.
        edge = contents[:3] + contents[-4:]
        page_edges[page] = {x['line_id'] for x in edge}
        for x in edge:
            if x['line_id'] not in protected and len(x['text']) <= 90:
                seen[x['text'].casefold()].add(page)
    repeated = {text for text, pages in seen.items() if len(pages) >= 2}
    for contents in per_page.values():
        last = contents[-4:]
        for x in last:
            if x['line_id'] in protected:
                continue
            if x['text'].casefold() in repeated:
                marked.add(x['line_id'])
        # A numeric page count immediately adjacent to a repeated footer is
        # also furniture, even when its page-specific digits differ.
        for i, x in enumerate(contents):
            if x['line_id'] in protected or x['line_id'] not in page_edges[x['page']]:
                continue
            near_footer = any(y['line_id'] in marked for y in contents[max(0, i-2):i] + contents[i+1:i+3])
            if (near_footer and re.fullmatch(r'[\d\s/\\\-.,|]+', x['text']) and
                len(x['text']) < 25):
                marked.add(x['line_id'])
    return marked


def chunk(folder: Path):
    ocr = source_file(folder)
    if not ocr.is_file():
        raise FileNotFoundError('Missing OCR files')
    validation_path = folder / 'validated_structure.json'
    if not validation_path.is_file():
        raise FileNotFoundError('Run structure detection and validation first')
    report = json.loads(validation_path.read_text(encoding='utf-8'))
    if report.get('schema') != 'document-structure-validated-v2':
        raise ValueError('Validator output is incompatible. Rerun validation')
    raw_structure = folder / 'structure_events_raw.json'
    if report.get('ocr_input_sha256') != hash_file(ocr) or report.get('structure_raw_sha256') != hash_file(raw_structure):
        raise ValueError('Structure validation is stale for OCR or structural observations. Rerun validate.sh')
    pages = [json.loads(s) for s in ocr.read_text(encoding='utf-8').splitlines() if s.strip()]
    original_lines = flatten(pages)
    raw_events = json.loads(raw_structure.read_text(encoding='utf-8')).get('events', [])
    lines, _, recovery_notes = prepare_virtual_lines(original_lines, raw_events)
    positions = {row['line_id']: i for i, row in enumerate(lines)}
    events = [e for e in report.get('candidate_instances', []) if e['line_id'] in positions]
    events.sort(key=lambda x: positions[x['line_id']])
    by_id = {e['line_id']: e for e in events}
    audit = [{'type': r.get('decision', 'rejected_structure_event'),
              'severity': ('info' if r.get('decision') == 'downgraded_to_body_text' else 'high'),
              'line_id': r.get('event', {}).get('line_id'), 'details': r['reasons']}
             for r in report.get('rejections', [])]
    audit.extend({**note, 'severity': 'medium'} for note in recovery_notes)
    audit.extend({'type': 'structure_review', 'severity': 'medium', 'message': m}
                 for m in report.get('warnings', []))
    furniture = page_furniture_candidates(lines, events)
    if furniture:
        audit.append({'type': 'excluded_page_furniture', 'severity': 'info',
                      'line_ids': [x['line_id'] for x in lines if x['line_id'] in furniture]})

    # Generic hierarchy: explicit scope links first. If a container heading is
    # visually placed *between* a primary-unit heading and its body, infer that
    # it may govern that preceding unit. The inference is always audited and
    # remains unverified until reviewed against the source page.
    primary_events = [e for e in events if e['role'] == 'primary_unit']
    container_events = [e for e in events if e['role'] == 'container']
    container_titles = {e['line_id'] for e in events if e['role'] == 'container_title'}
    nonbody_lines = {e['line_id'] for e in events if e['role'] in
                     ('container', 'container_title', 'document_title', 'page_furniture')}
    inferred_scopes = {}
    for e in container_events:
        if e.get('scope_start_line_id'):
            continue
        pos = positions[e['line_id']]
        earlier = [u for u in primary_events if positions[u['line_id']] < pos]
        if not earlier:
            continue
        preceding = earlier[-1]
        preceding_pos = positions[preceding['line_id']]
        # No other primary unit or unmarked body line between the two headings.
        between = lines[preceding_pos + 1:pos]
        if any(row['line_id'] not in nonbody_lines for row in between):
            continue
        following = next((positions[u['line_id']] for u in primary_events
                          if positions[u['line_id']] > pos), len(lines))
        after = [row for row in lines[pos + 1:following]
                 if row['line_id'] not in nonbody_lines]
        if not after:
            continue
        # Require that the old unit was not already in an active unit body.
        # A true boundary with body after the container supports retrospective
        # grouping, but cannot prove it without viewing the PDF.
        inferred_scopes[e['line_id']] = preceding['line_id']
        audit.append({'type': 'inferred_retrospective_container_scope',
                      'severity': 'medium', 'container_line_id': e['line_id'],
                      'unit_heading_line_id': preceding['line_id'],
                      'message': 'Container appears after a unit heading and before its body; visually verify'})

    containers = []
    for e in events:
        if e['role'] != 'container': continue
        start_id = e.get('scope_start_line_id') or inferred_scopes.get(e['line_id']) or e['line_id']
        containers.append({
            'id': f'container_{len(containers)+1:04d}',
            'label': e['exact_text'], 'level': e['hierarchy_level'],
            'source_line_id': e['line_id'],
            'effective_start_line_id': start_id,
            'effective_position': positions[start_id],
            'visual_status': ('inferred_scope_requires_pdf_review' if e['line_id'] in inferred_scopes else 'unverified_pdf'), 'title': None,
            'parent_container_id': None, 'unit_ids': [],
        })
    cont_by_line = {c['source_line_id']: c for c in containers}
    attached_title_lines = set()
    for e in events:
        if e['role'] == 'container_title':
            target = cont_by_line.get(e.get('parent_heading_line_id'))
            if target:
                if target['title'] is not None:
                    audit.append({'type': 'multiple_titles_for_container', 'severity': 'medium',
                                  'line_id': e['line_id']})
                else:
                    target['title'] = e['exact_text']
                    attached_title_lines.add(e['line_id'])
            else:
                audit.append({'type': 'unresolved_container_title', 'severity': 'medium',
                              'line_id': e['line_id'], 'text': e['exact_text']})
    containers.sort(key=lambda c: (c['effective_position'], c['level'], positions[c['source_line_id']]))
    active = []
    for c in containers:
        while active and active[-1]['level'] >= c['level']:
            active.pop()
        c['parent_container_id'] = active[-1]['id'] if active else None
        active.append(c)

    def ancestry(position):
        chain = []
        for c in containers:
            if c['effective_position'] > position: break
            while chain and chain[-1]['level'] >= c['level']:
                chain.pop()
            chain.append(c)
        return chain

    structural_lines = {
        e['line_id'] for e in events if e['role'] in ('document_title', 'container')
    } | attached_title_lines
    starts = [e for e in events if e['role'] == 'primary_unit']
    start_positions = [positions[e['line_id']] for e in starts]
    preamble = []
    chunks = []

    if not starts:
        # Safe fallback: never fabricate article/section boundaries.
        audit.append({'type': 'no_primary_units_discovered', 'severity': 'high',
                      'action': 'One document-level draft chunk generated; review structure.'})
        title = next((e['exact_text'] for e in events if e['role'] == 'document_title'), 'Document')
        # No reliable units: keep EVERY OCR line in the fallback, including headings.
        entries = [x for x in lines if x['line_id'] not in furniture]
        chunks.append({'chunk_id': 'unit_0001', 'unit_label': title, 'unit_type': 'document',
                       'unit_identifier': None, 'article_number': None, 'article_label': title,
                       '_entries': entries, 'heading_line_id': None,
                       'container_path': [], 'chapter': None, 'chapter_title': None})
    else:
        for i, ev in enumerate(starts):
            start = start_positions[i]
            end = start_positions[i+1] if i+1 < len(starts) else len(lines)
            ancestors = ancestry(start)
            # Preserve body text and internal markers. Keep unlinked titles in text.
            body = [line for line in lines[start+1:end]
                    if line['line_id'] not in structural_lines and line['line_id'] not in furniture]
            ident = ev.get('unit_identifier')
            number = unit_number(ident)
            kind = ev.get('unit_kind') or 'legal_unit'
            chunk_id = f'unit_{i+1:04d}'
            chunks.append({
                'chunk_id': chunk_id, 'unit_label': ev['exact_text'], 'unit_type': kind,
                'unit_identifier': ident, 'article_number': number,
                'article_label': ev['exact_text'],
                'heading_line_id': ev['line_id'], '_entries': body,
                'container_path': [{'id': c['id'], 'label': c['label'], 'title': c['title'],
                                    'level': c['level']} for c in ancestors],
                'chapter': ancestors[-1]['label'] if ancestors else None,
                'chapter_title': ancestors[-1]['title'] if ancestors else None,
            })
            for c in ancestors:
                c['unit_ids'].append(chunk_id)
            if not body:
                audit.append({'type': 'empty_unit_body', 'severity': 'high', 'unit_id': chunk_id})
        preamble = [x for x in lines[:start_positions[0]]
                    if x['line_id'] not in structural_lines and x['line_id'] not in furniture]
        if preamble:
            audit.append({'type': 'unassigned_preamble', 'severity': 'info',
                          'line_count': len(preamble)})

    for chunk in chunks:
        entries = chunk.pop('_entries')
        # Do not rewrite legal text. Source-line whitespace is the existing OCR representation.
        chunk['text'] = '\n'.join(([chunk['unit_label']] if chunk['heading_line_id'] else []) +
                                 [x['text'] for x in entries])
        chunk['char_count'] = len(chunk['text'])
        full = ([lines[positions[chunk['heading_line_id']]]] if chunk['heading_line_id'] else []) + entries
        chunk['source_pages'] = list(dict.fromkeys(x['page'] for x in full))
        chunk['start_page'] = min(chunk['source_pages']) if full else None
        chunk['end_page'] = max(chunk['source_pages']) if full else None
        chunk['source_spans'] = make_spans(full)
        chunk['source_segments'] = [{'source_line_id': x['source_line_id'],
                                     'page': x['page'], 'line_index': x['line_index'],
                                     'char_start': x['char_start'], 'char_end': x['char_end']}
                                    for x in full]
        chunk['status'] = 'draft_requires_pdf_review'
        # A terminal boundary with no body, or just a date-like metadata line,
        # is not a complete unit. Conservative, not a document-specific date key.
        if chunk is chunks[-1] and chunk['heading_line_id']:
            substantive = [x['text'] for x in entries if x['text'].strip()]
            dateish = (len(substantive) == 1 and
                bool(re.search(r'\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}', substantive[0])) and
                len(substantive[0]) < 100)
            if not substantive or dateish:
                chunk['status'] = 'incomplete_at_document_end'
                audit.append({'type': 'incomplete_terminal_unit', 'severity': 'medium',
                              'unit_id': chunk['chunk_id'],
                              'message': 'Last unit lacks substantive body in selected PDF pages'})
        chunk['definitions'] = []
        chunk['subitems'] = []
        chunk['subitem_markers'] = []
        chunk['outline'] = []
        # Each accepted structural start is retained. Build a hierarchy from
        # source-grounded VLM parent links, then from the relative observed
        # levels. Never impose a document-wide enumerator punctuation style.
        entry_pos = {e['line_id']: idx for idx, e in enumerate(entries)}
        entry_ids = set(entry_pos)
        markers = [x for x in events if x['role'] in ('subunit', 'definition')
                   and x['line_id'] in entry_ids]
        markers.sort(key=lambda x: positions[x['line_id']])
        marker_by_line = {x['line_id']: x for x in markers}
        root_id = chunk['heading_line_id']
        parent_ids = {}
        depths = {}
        nodes = {}
        def marker_parts(event):
            """Parse one grounded line-leading enumerator (no alphabet lists)."""
            text = structural_start(event.get('exact_text', ''))
            first = re.match(r'^\s*([^\W\d_][\u0640]*|[\d]+)\s*[.\-\)\u2010-\u2015]\s*',
                             text, re.UNICODE)
            if not first:
                # Punctuation/letter/number can collapse into one OCR run.
                compound = re.match(r'^\.\s*([^\W\d_])\s*[\d]+[.\-\)]\s*\S', text, re.UNICODE)
                if compound:
                    return 'alphabetic', compound.group(1)
                if text.startswith('.'):
                    after_dot = structural_start(text[1:])
                    reversed_letter = re.match(r'^([^\W\d_])\s+\S', after_dot, re.UNICODE)
                    if reversed_letter:
                        return 'alphabetic', reversed_letter.group(1)
                fallback = str(event.get('unit_identifier') or '').strip()
                if (event.get('status') == 'inferred_requires_pdf_review' and
                    len(fallback) == 1 and fallback.isalpha()):
                    return 'alphabetic', fallback
                return None, None
            tok = first.group(1).replace('\u0640', '')
            return ('numeric' if tok.isdecimal() else 'alphabetic'), tok

        # A heading's numeric/lettered series is evidence stronger than a VLM
        # parent link that crosses an established sibling series. Hierarchy
        # levels and trusted parents remain useful whenever they agree.
        last_by_type = {}
        for j, event in enumerate(markers):
            eid = event['line_id']
            role = event['role']
            explicit = event.get('parent_heading_line_id')
            parent_id = root_id
            family, token = marker_parts(event)
            if role == 'subunit':
                previous_family = last_by_type.get(family) if family else None
                previous_event = marker_by_line.get(previous_family)
                previous_parent = parent_ids.get(previous_family)
                previous_level = (previous_event or {}).get('hierarchy_level')
                level = event.get('hierarchy_level')
                prior = markers[j - 1] if j else None
                prior_id = prior['line_id'] if prior else None
                prior_family, _ = marker_parts(prior) if prior else (None, None)

                # When item numbering continues as 1,2,3,4, preserve the
                # previous sibling group's parent despite page/model drift.
                same_series = False
                if family == 'numeric' and previous_family:
                    _, last_tok = marker_parts(previous_event)
                    try:
                        same_series = int(token) == int(last_tok) + 1
                    except (TypeError, ValueError):
                        pass
                if same_series:
                    parent_id = previous_parent or root_id
                elif family == 'alphabetic' and previous_family:
                    # An alphabetic item following nested numeric items usually
                    # resumes the alphabetic sibling level (e.g. ... و, 1,2,3, ز).
                    if (prior_family == 'alphabetic' and
                            isinstance(level, int) and isinstance(previous_level, int)
                            and level > previous_level and explicit == previous_family):
                        parent_id = previous_family
                    else:
                        parent_id = previous_parent or root_id
                elif family == 'numeric' and prior and prior_family == 'alphabetic':
                    # Most laws use distinct enumerator families for nested
                    # lists. Require source structure evidence: increasing
                    # hierarchy_level, an introductory ':', or a compound
                    # line marker 'A. 1.' on the preceding element.
                    prior_level = prior.get('hierarchy_level')
                    prior_text = structural_start(prior.get('exact_text', '')).strip()
                    # A list introducer may appear in a *continuation* line,
                    # not the VLM's initial subunit observation. In a page
                    # break such as "A. ...\n... categories:\n1. ...", using
                    # only prior['exact_text'] silently loses this hierarchy.
                    # Look strictly between the immediately previous observed
                    # subunit and this first numeric item; no arbitrary scan.
                    preceding_lines = entries[entry_pos[prior_id]:entry_pos[eid]]
                    last_source_line = next((x['text'] for x in reversed(preceding_lines)
                                             if structural_start(x['text']).strip()), '')
                    source_list_introducer = ends_in_list_introducer(last_source_line)
                    compound = parse_compound_enumerator(prior_text) is not None
                    nested = (compound or source_list_introducer or
                              ends_in_list_introducer(prior_text) or
                              (isinstance(level, int) and isinstance(prior_level, int)
                               and level > prior_level))
                    if nested:
                        parent_id = prior_id
                elif explicit == root_id or explicit in nodes:
                    parent_id = explicit
                elif isinstance(level, int):
                    candidates = [e for e in markers[:j]
                                  if isinstance(e.get('hierarchy_level'), int)
                                  and e['hierarchy_level'] < level
                                  and e['line_id'] in nodes]
                    if candidates:
                        parent_id = candidates[-1]['line_id']

                # Strong, local VLM evidence can override an uninformative
                # fallback, but not a verified numeral sibling run.
                if parent_id == root_id and explicit in nodes and not same_series:
                    explicit_family, _ = marker_parts(marker_by_line[explicit])
                    if explicit_family != family:
                        parent_id = explicit
                if family:
                    last_by_type[family] = eid
                # End of nested list followed by a new alphabetic sibling:
                # the prior numeric run must NOT constrain future lists.
                if family == 'alphabetic':
                    last_by_type.pop('numeric', None)
            elif role == 'definition':
                last_by_type.clear()
            if (role == 'subunit' and explicit in (set(nodes) | {root_id}) and parent_id != explicit):
                audit.append({'type': 'hierarchy_parent_override', 'severity': 'medium',
                              'unit_id': chunk['chunk_id'], 'line_id': eid,
                              'vlm_parent_line_id': explicit,
                              'resolved_parent_line_id': parent_id,
                              'message': 'Local sibling/list evidence overrides a conflicting VLM parent; review PDF'})
            parent_ids[eid] = parent_id
            depths[eid] = depths.get(parent_id, 0) + 1
            node = {'line_id': eid, 'role': role, 'label': None,
                    'parent_line_id': parent_id, 'children': []}
            nodes[eid] = node
            if parent_id in nodes:
                nodes[parent_id]['children'].append(node)
            else:
                chunk['outline'].append(node)

        # For a parent item, preserve all its descendant text up to the next
        # same-level or higher-level boundary. Its own introductory text is
        # also available separately (no duplicated sections by accident).
        for j, event in enumerate(markers):
            eid = event['line_id']
            role = event['role']
            pos = entry_pos[eid]
            limit = len(entries)
            for later in markers[j + 1:]:
                if depths[later['line_id']] <= depths[eid]:
                    limit = entry_pos[later['line_id']]
                    break
            subtree = entries[pos:limit]
            descendants = {key for key in marker_by_line
                           if key != eid and pos < entry_pos[key] < limit}
            first_descendant = min((entry_pos[key] for key in descendants), default=limit)
            own = entries[pos:first_descendant]
            full_text = '\n'.join(x['text'] for x in subtree)
            item = {'line_id': eid, 'parent_line_id': parent_ids[eid],
                    'hierarchy_depth': depths[eid],
                    'hierarchy_level': event.get('hierarchy_level'),
                    'children': [node['line_id'] for node in nodes[eid]['children']],
                    'text': full_text, 'own_text': '\n'.join(x['text'] for x in own),
                    'source_pages': list(dict.fromkeys(x['page'] for x in subtree)),
                    'source_spans': make_spans(subtree),
                    'status': event.get('status', 'unverified_pdf')}
            if role == 'definition':
                head = event['exact_text']
                pair = next(((head[:head.index(sep)].strip(), head[head.index(sep)+1:].strip())
                             for sep in (':', '：') if sep in head), None)
                # Do not turn an entire OCR sentence into a 'term' when a
                # punctuation mark went missing. Preserve raw text for review.
                hanging = (not pair and len(own) > 1 and bool(re.match(r'^[:：]\s*\S', structural_start(own[1]['text']))))
                term = (event.get('unit_identifier') or (pair[0] if pair else head if hanging else None))
                definition_text = (('\n'.join(x['text'] for x in own)).partition(':')[2].strip()
                                   if pair else '\n'.join(x['text'] for x in own))
                if hanging:
                    definition_text = structural_start(own[1]['text'])[1:].strip()
                    if len(own) > 2:
                        definition_text += '\n' + '\n'.join(x['text'] for x in own[2:])
                if pair:
                    definition_text = pair[1] + ('\n' + '\n'.join(x['text'] for x in own[1:])
                                                if len(own) > 1 else '')
                if term is None:
                    audit.append({'type': 'unresolved_definition_term', 'severity': 'medium',
                                  'line_id': eid, 'unit_id': chunk['chunk_id'],
                                  'message': 'OCR delimiter missing; source definition preserved without invented term'})
                chunk['definitions'].append({'term': term, 'label': term or head,
                                             'definition_text': definition_text, **item})
                nodes[eid]['label'] = term or head
            else:
                marker = event.get('unit_identifier') or event.get('observed_list_marker')
                # When a reversed punctuation glyph precedes a *compound*
                # letter+number marker ('.B1.'), its letter is the parent
                # marker and the digit is an embedded child. Keep the original
                # evidence in OCR, but expose an unambiguous node label.
                # Parse the *actual OCR source line*, not the VLM's
                # whitespace-normalized echo; source offsets must stay exact.
                compound = parse_compound_enumerator(entries[pos]['text'])
                if compound:
                    # Prefer the grounded *leading* source marker over a
                    # flattened VLM identifier such as "A . 1". The numeric
                    # item is represented independently below.
                    marker = compound[0]
                if marker is None:
                    m = re.match(r'^\s*([^\W_]+)\s*[.\-)–—]', event['exact_text'], re.UNICODE)
                    marker = m.group(1) if m else event['exact_text']
                chunk['subitems'].append({'marker': marker, 'label': marker, **item})
                chunk['subitem_markers'].append({'page': event['page'], 'marker': marker})
                nodes[eid]['label'] = marker
                # A single OCR line can encode two explicit levels, e.g.
                # Unicode-letter + separator + digit + separator. Do not lose
                # the first numbered child because it shares the parent's
                # physical line. Add a source-backed *virtual* child, retaining
                # the source line and recording the byte-independent offset.
                observed_line = entries[pos]['text']
                compound = parse_compound_enumerator(observed_line)
                if compound:
                    child_id = eid + '__embedded_numeric'
                    child_label = compound[1]
                    child_body = '\n'.join(x['text'] for x in own)
                    child_body = child_body[compound[2]:]
                    child = {
                        'line_id': child_id, 'parent_line_id': eid,
                        'hierarchy_depth': depths[eid] + 1,
                        'hierarchy_level': None, 'children': [],
                        'marker': child_label, 'label': child_label,
                        'text': child_body, 'own_text': child_body,
                        'source_pages': list(dict.fromkeys(x['page'] for x in own)),
                        'source_spans': make_spans(own),
                        'source_line_id': entries[pos]['source_line_id'],
                        'source_char_start': entries[pos]['char_start'] + compound[2],
                        'source_marker_raw': observed_line[:compound[2] + len(child_label)],
                        'status': 'inferred_requires_pdf_review',
                        'recovery_note': 'Explicit nested marker found on the same physical OCR line',
                    }
                    chunk['subitems'].append(child)
                    chunk['subitem_markers'].append({'page': event['page'], 'marker': child_label})
                    child_node = {'line_id': child_id, 'role': 'subunit',
                                  'label': child_label, 'parent_line_id': eid,
                                  'children': []}
                    nodes[eid]['children'].insert(0, child_node)
                    item['children'].insert(0, child_id)
                    audit.append({'type': 'embedded_compound_list_marker',
                                  'severity': 'medium', 'line_id': eid,
                                  'message': 'Combined letter/number item split virtually; original OCR retained'})
        # The header is preserved exactly as OCR provided; inline trailing
        # numerals may be superscript footnote references. Surface a separate,
        # explicitly unverified candidate instead of deleting or renumbering it.
        ident = chunk.get('unit_identifier')
        tail = re.search(r'([:：])\s*([\d]+)\s*$', chunk['unit_label'])
        if tail and ident is not None and not str(ident).strip().isdecimal():
            chunk['heading_note_marker_candidate'] = tail.group(2)
            chunk['display_label_candidate'] = chunk['unit_label'][:tail.start()].rstrip()
            audit.append({'type': 'inline_heading_note_candidate', 'severity': 'info',
                          'unit_id': chunk['chunk_id'], 'marker': tail.group(2),
                          'message': 'Possible superscript reference; original OCR preserved'})
        duplicate_terms = [k for k, n in Counter(d['term'] for d in chunk['definitions']).items() if n > 1]
        if duplicate_terms:
            audit.append({'type': 'duplicate_definition_label', 'severity': 'high',
                          'unit_id': chunk['chunk_id'], 'terms': duplicate_terms})
        if chunk['char_count'] > 6000:
            audit.append({'type': 'long_unit_review', 'severity': 'info',
                          'unit_id': chunk['chunk_id'], 'characters': chunk['char_count']})

    # Fail-open for preservation, fail-closed for trust: document-native
    # numbered unit gaps are sent to PDF review, never fabricated or silently
    # renumbered. Ordinal/textual identifiers are not guessed.
    numbered = [(c['chunk_id'], c.get('article_number')) for c in chunks
                if c.get('article_number') is not None]
    for (prev_id, before), (next_id, after) in zip(numbered, numbered[1:]):
        if after > before + 1:
            audit.append({'type': 'unit_number_gap', 'severity': 'high',
                          'preceding_unit_id': prev_id, 'following_unit_id': next_id,
                          'missing_identifiers': list(range(before + 1, min(after, before + 21))),
                          'message': 'Nonconsecutive source unit IDs; check OCR/structure; do not invent text'})
    for page in pages:
        uncertain = page.get('uncertain_fragments') or []
        if uncertain:
            audit.append({'type': 'ocr_uncertain_fragments', 'severity': 'medium',
                          'page': page['page_number'], 'count': len(uncertain),
                          'message': 'Model-reported OCR uncertainty; compare to source PDF'})
    suspicious = [x['line_id'] for x in original_lines if '\ufffd' in x['text']]
    if suspicious:
        audit.append({'type': 'ocr_replacement_characters', 'severity': 'high',
                      'line_ids': suspicious,
                      'message': 'Unicode replacement glyphs in OCR; PDF review/re-OCR required'})

    tree = {'schema': 'document-tree-v2', 'status': 'draft_requires_pdf_review',
            'document_titles': [e['exact_text'] for e in events if e['role'] == 'document_title'],
            # Removed from clean chunk text, but still inspectable with provenance.
            # This can include legal footnotes as well as ordinary page furniture;
            # do NOT silently classify these as worthless or delete them.
            'excluded_source_lines': [
                {'line_id': x['line_id'], 'page': x['page'], 'text': x['text'],
                 'classification': 'page_furniture_or_note_candidate'}
                for x in lines if x['line_id'] in furniture],
            'containers': [{k: v for k, v in c.items() if k != 'effective_position'} for c in containers],
            'units': [{'chunk_id': c['chunk_id'], 'label': c['unit_label'],
                       'container_path': c['container_path']} for c in chunks]}
    return chunks, audit, preamble, pages, tree


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=Path('outputs/test'))
    out = ap.parse_args().out
    chunks, audit, preamble, pages, tree = chunk(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'article_chunks.json').write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'document_tree.json').write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'chunking_audit.json').write_text(json.dumps({
        'quality': 'DRAFT; visual PDF and OCR correctness unverified',
        'pages_processed': [pages[0]['page_number'], pages[-1]['page_number']],
        'chunk_count': len(chunks), 'warnings': audit, 'preamble': preamble,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Draft document units:', len(chunks), '| audit items:', len(audit))
    print('Arabic HTML report:', generate_report(out))

if __name__ == '__main__':
    main()

