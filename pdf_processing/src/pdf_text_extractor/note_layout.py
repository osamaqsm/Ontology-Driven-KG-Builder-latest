"""Document-independent discovery of small-font page notes.

Identifies note regions based on relative font size and a physical numeric
marker followed by a punctuation glyph. It does NOT infer which article a
note annotates unless the source establishes that relationship. Source spans
and coordinates remain available for audit. No statute- or word-specific rules.
"""
from __future__ import annotations
from statistics import median
import re
import unicodedata as U

def inspect_page_notes(page):
    data=page.get_text('dict',sort=False)
    lines=[]
    for b in data.get('blocks',()):
        if b.get('type')!=0:continue
        for ln in b.get('lines',()):
            spans=[sp for sp in ln['spans'] if sp.get('text','').strip()]
            if not spans:continue
            txt=''.join(sp['text'] for sp in spans).strip()
            lines.append({'text':txt,'bbox':tuple(ln['bbox']),
                          'size':median(sp['size'] for sp in spans),
                          'baseline':median(sp['origin'][1] for sp in spans)})
    if len(lines)<2:return []
    sizes=sorted(l['size'] for l in lines)
    main=median(sizes[len(sizes)//3:])
    eligible=[l for l in lines if l['size']<.84*main and l['bbox'][1]>.55*page.rect.height]
    if not eligible:return []
    bands=[]
    for line in sorted(eligible,key=lambda l:l['baseline']):
        if bands and abs(line['baseline']-bands[-1][0]['baseline'])<=max(.55,.12*line['size']):
            bands[-1].append(line)
        else:bands.append([line])
    notes=[]
    for band in bands:
        band.sort(key=lambda l:-l['bbox'][2])
        if len(band)<2:continue
        # Numeric marker may be separated into its own PDF text line, while
        # the hyphen appears in a distinct span with the same baseline.
        first=U.normalize('NFKC',band[0]['text'])
        if not re.fullmatch(r'[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}',first):continue
        next_text=U.normalize('NFKC',band[1]['text'])
        if not re.match(r'^[-.)]',next_text):continue
        text=' '.join(l['text'] for l in band)
        notes.append({'marker':first,'text':text,
                      'bbox':[round(min(l['bbox'][0] for l in band),2),
                              round(min(l['bbox'][1] for l in band),2),
                              round(max(l['bbox'][2] for l in band),2),
                              round(max(l['bbox'][3] for l in band),2)],
                      'font_size':round(median(l['size'] for l in band),2),
                      'association':'unresolved',
                      'basis':'relative small-font and baseline-aligned numeric note marker'})
    return notes
