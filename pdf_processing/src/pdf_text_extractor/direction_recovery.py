"""Document-independent reconstruction of lines encoded in visual LTR order.

No vocabulary, PDF identifier, statute, or language model. Only Unicode script
categories and measured positions of glyphs from the input PDF. The repair is
opt-in per *line* when the overwhelming majority of inked Arabic glyphs are
laid out with increasing x even though a normal RTL stream has decreasing x.
"""
from __future__ import annotations
import re
import unicodedata as U
from statistics import median

ARABIC_MARKS = r'\u064b-\u065f\u0670\u06d6-\u06ed'

def _arabic_letter(value: str) -> bool:
    if not value: return False
    normalized=U.normalize('NFKC',value)
    return bool(normalized) and U.category(normalized[0]).startswith('L') and ('ARABIC' in U.name(normalized[0],''))

def direction_evidence(chars):
    """Return (increasing_fraction, decreasing_fraction, visible_arabic_count)."""
    ar=[c for c in chars if _arabic_letter(c.get('c','')) and
        (c['bbox'][2]-c['bbox'][0])>.18]
    if len(ar)<20:return 0.,0.,len(ar)
    mids=[(c['bbox'][0]+c['bbox'][2])/2 for c in ar]
    dx=[b-a for a,b in zip(mids,mids[1:])]
    # Exclude mere kerning noise or combining marks (which are already filtered).
    substantial=[v for v in dx if abs(v)>.20]
    if len(substantial)<15:return 0.,0.,len(ar)
    return (sum(v>0 for v in substantial)/len(substantial),
            sum(v<0 for v in substantial)/len(substantial),len(ar))

def reversed_run_candidate(chars):
    plus,minus,n=direction_evidence(chars)
    # High evidence threshold, not a heuristic Arabic-word detector.
    return n>=20 and plus>=.90 and minus<=.10

def restore_visual_run(chars):
    """Recover logical Arabic order while protecting numerals/combining marks.

    The individual 'characters' already come from the source PDF. Reversing
    their visual run is correct only after direction_evidence() passes.
    Numeric runs are reoriented as units so e.g. 123 remains 123.
    """
    original=''.join(c['c'] for c in chars)
    # Capture a separately emitted bullet if one occurs at the stream start.
    prefix=''
    m=re.match(r'^\s*([\u0621-\u064a]|[0-9]{1,3})([-.:])\s+', original)
    if m and len(original)>len(m.group())+20:
        prefix=m.group(1)+m.group(2)+' '
        original=original[m.end():]
    # Reverse the glyph stream into logical RTL order. Shift numerals back to
    # LTR ordering inside their own sequence, but NOT across adjacent tokens.
    reversed_text=original[::-1]
    reversed_text=re.sub(r'[0-9\u0660-\u0669\u06f0-\u06f9]{2,}',lambda m:m.group()[::-1],reversed_text)
    # Reverse paired neutral brackets from visual stream to logical orientation.
    reversed_text=reversed_text.translate(str.maketrans('()[]{}',')(][}{'))
    # Source may use elongation to justify words; removing tatweel isn't a
    # guess about a missing letter or word.
    reversed_text=reversed_text.replace('\u0640','')
    # A reversed PDF stream sometimes contains a visibly attached combining
    # mark separated by synthetic whitespace. Reattach marks only when both
    # neighbors are Arabic letters. No dictionary or word substitution.
    reversed_text=re.sub(r'(?<=[\u0621-\u064a])\s+(['+ARABIC_MARKS+r'])\s*(?=[\u0621-\u064a])',r'\1',reversed_text)
    reversed_text=U.normalize('NFKC',reversed_text)
    # Preserve all letters/digits. If a reconstruction alters their multiset,
    # reject it rather than inferring characters.
    from collections import Counter
    def content_bag(s):
        return Counter(ch for ch in U.normalize('NFKC',s) if ch.isalpha() or ch.isdigit())
    # Tatweel is not a letter semantically, but Python's isalpha is True.
    def bag(s):
        return Counter(ch for ch in U.normalize('NFKC',s) if (ch.isalpha() and ch!='\u0640') or ch.isdigit())
    if bag(prefix+original) != bag(prefix+reversed_text):
        return None
    return prefix+reversed_text.strip()

def remove_overlapping_artificial_spaces(chars):
    """Drop only word-internal PDF 'spaces' whose boxes overlap both neighbors.

    Such glyphs are often placeholders covering both Arabic letters (common
    with separately positioned combining marks). Real spaces sit *between*
    ink glyphs rather than on top of both. Changes preserve all characters.
    """
    removed=[];out=[]
    for i,c in enumerate(chars):
        if c['c']!=' ':
            out.append(c['c']);continue
        previous=next((chars[j] for j in range(i-1,-1,-1)
                       if _arabic_letter(chars[j]['c']) and chars[j]['bbox'][2]-chars[j]['bbox'][0]>.20),None)
        following=next((chars[j] for j in range(i+1,len(chars))
                        if _arabic_letter(chars[j]['c']) and chars[j]['bbox'][2]-chars[j]['bbox'][0]>.20),None)
        if previous is None or following is None:
            out.append(' ');continue
        rect=c['bbox'];width=rect[2]-rect[0]
        if width<=.20:
            out.append(' ');continue
        def overlap(other):
            r=other['bbox']; return max(0,min(rect[2],r[2])-max(rect[0],r[0]))/max(.01,min(width,r[2]-r[0]))
        if (overlap(previous)>.30 and overlap(following)>.30
            and abs(previous['origin'][1]-following['origin'][1])<max(1.8,(previous['bbox'][3]-previous['bbox'][1])*.20)):
            removed.append(i)
        else:out.append(' ')
    return ''.join(out),removed
