"""Generic, geometry-backed *readable* text layout for digital PDFs.

No language-model corrections, keyword rules, assumed laws, article sequences or
font-family lists. Only use glyph positions, bidirectional scripts and Unicode
punctuation categories. Fail conservatively when reading order is ambiguous.
"""
from __future__ import annotations
import re
import unicodedata as U
from dataclasses import dataclass
from statistics import median
from typing import Sequence


@dataclass
class PhysicalLine:
    text: str
    bbox: tuple[float,float,float,float]
    size: float
    source_id: int
    chars: list


def _ar(c):
    return ('\u0621' <= c <= '\u064a' or '\u066e' <= c <= '\u06ff')


def text_direction(s):
    ar=sum(_ar(c) for c in s)
    latin=sum('A'<=c<='Z' or 'a'<=c<='z' for c in s)
    return 'rtl' if ar>=latin and ar>0 else 'ltr'


def punctuation_from_geometry(text,chars):
    """Change a punctuation run only if the glyph boxes prove its placement."""
    if not chars:return text,0
    glyphs=[c for c in chars if c['c'].strip() and (c['bbox'][2]-c['bbox'][0])>0.12]
    fixes=0
    # Balanced visual-order brackets: in RTL streams glyph ')' may be
    # physically to the right of '(' even though the logical pair is '('..')'.
    # Move only *isolated* single-token pairs on the same PDF line with
    # matched source glyph coordinates. No statute terms, font names, or words.
    source=''.join(c['c'] for c in chars)
    for m in list(re.finditer(r'\)\s*([^\s()]{1,40})\s*\(', source)):
        if any(ch.isspace() for ch in m.group()):
            continue  # adjacent references like '(32) و (33)' must not be merged
        closer=chars[m.start()];opener=chars[m.end()-1]
        if (closer['bbox'][0]>opener['bbox'][0]+.3
            and abs(closer['origin'][1]-opener['origin'][1])<=max(2.0, .3*min(closer['bbox'][3]-closer['bbox'][1],opener['bbox'][3]-opener['bbox'][1]))):
            fixed='('+m[1]+')'
            # Respect derived text modifications and avoid repeated tokens;
            # use exact original text in a line at most once per source pair.
            if m[0] in text:
                text=text.replace(m[0],fixed,1);fixes+=1
    # PDF operators can emit right-to-left parentheses out of stream order,
    # e.g. source [')' '(' 'ج'] even though x positions mean ['(' 'ج' ')'].
    for i in range(len(glyphs)-2):
        a,b,c=glyphs[i:i+3]
        if (a['c']==')' and b['c']=='(' and _ar(c['c'])
                and b['bbox'][0]>c['bbox'][0]>a['bbox'][0]):
            original=')('+c['c'];fixed='('+c['c']+')'
            if original in text:
                text=text.replace(original,fixed,1);fixes+=1
    # A single-letter or numeral paragraph marker may be emitted as `.ب`
    # even though the glyph lies to the right of the dot: logical `ب.`.
    # This is Unicode/geometry-based and never assumes a specific list label.
    marker=re.match(r'^\s*([.])([\u0621-\u064a]|[0-9]{1,3})(?=\s)',text)
    if marker:
        punctuation=next((c for c in glyphs if c['c']==marker[1]),None)
        letter=next((c for c in glyphs if c['c']==marker[2][0]),None)
        if punctuation is not None and letter is not None and letter['bbox'][0]>punctuation['bbox'][0]:
            text=text[:marker.start()]+marker[2]+marker[1]+text[marker.end():]
            fixes+=1
    # Sentence-ending punctuation emitted before its actual Arabic word.
    # Glyph coordinates, not vocabulary, determine whether it is a suffix.
    m=re.match(r'^\s*([.،؛!?؟:])([\u0621-\u064a]{2,})(?=\s|$)',text)
    if m:
        pun=m[1];word=m[2]
        puncts=[c for c in glyphs if c['c']==pun]
        ar=[c for c in glyphs if _ar(c['c'])]
        if (len(puncts)==1 and len(ar)>=2 and
                all(c['bbox'][0] > puncts[0]['bbox'][0] for c in ar)):
            text=text[:m.start()]+word+pun+text[m.end():];fixes+=1
    return text,fixes


def assemble_lines(lines: Sequence[PhysicalLine]):
    """Merge adjacent fragments *on the same visual line*, not paragraphs.

    This recovers references like 'المادة 12' where digits were emitted in
    separate PDF text blocks. Distant columns are intentionally not merged.
    """
    items=[l for l in lines if l.text.strip()]
    if not items:return '',{'same_line_joins':0,'punctuation_fixes':0,'ambiguous_gaps':0}
    punct_count=0
    for l in items:
        l.text,k=punctuation_from_geometry(l.text,l.chars)
        punct_count+=k
    items=sorted(items,key=lambda l:(l.bbox[1],l.bbox[0]))
    bands=[]
    for li in items:
        y=(li.bbox[1]+li.bbox[3])/2
        choose=None; distance=float('inf')
        for band in bands:
            b=band[0];yb=(b.bbox[1]+b.bbox[3])/2
            d=abs(y-yb)
            if d<distance and d<=0.27*min(li.size,b.size):
                choose=band;distance=d
        if choose is None:
            choose=[];bands.append(choose)
        choose.append(li)
    bands.sort(key=lambda b: min(l.bbox[1] for l in b))
    lines_out=[];joined=0;ambig=0
    for band in bands:
        direction=text_direction(' '.join(l.text for l in band))
        if direction=='rtl': band.sort(key=lambda l:-l.bbox[2])
        else:band.sort(key=lambda l:l.bbox[0])
        groups=[]
        for item in band:
            if not groups:
                groups.append([item]);continue
            last=groups[-1][-1]
            gap=(last.bbox[0]-item.bbox[2]) if direction=='rtl' else (item.bbox[0]-last.bbox[2])
            # Relative to line's text size, rather than fixed characters or
            # law-specific indentation. Prevent accidental column merging.
            threshold=1.6*min(item.size,last.size)
            if -0.28*threshold<=gap<=threshold:
                groups[-1].append(item);joined+=1
            else:
                if gap>threshold:ambig+=1
                groups.append([item])
        for group in groups:
            text=''
            for it in group:
                frag=it.text.strip()
                if not frag:continue
                if not text:text=frag
                else:
                    # The PDF fragment may already include spaces. For Arabic
                    # labels + digits, a single word-boundary is appropriate.
                    if text[-1] in '([{': sep=''
                    elif frag[0] in '.,;:!?؟،؛)]}': sep=''
                    else:sep=' '
                    text+=sep+frag
            if text:lines_out.append(text)
    return '\n'.join(lines_out),{'same_line_joins':joined,'punctuation_fixes':punct_count,
                                 'ambiguous_gaps':ambig}
