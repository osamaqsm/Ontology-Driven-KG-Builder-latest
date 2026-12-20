"""Conservative page geometry processing for digital PDFs (general RTL/LTR)."""
from __future__ import annotations
import re
import unicodedata as U
from statistics import median
from .direction_recovery import reversed_run_candidate, restore_visual_run, remove_overlapping_artificial_spaces


def charlist(line):
    return [c for s in line.get('spans',()) for c in s.get('chars',())]


def _arabic(c):
    if not c:return False
    return '\u0600'<=c<='\u06ff' or '\ufb50'<=c<='\ufeff'


def visual_presentation_fraction(txt):
    ar=[c for c in txt if _arabic(c)]
    return sum('\ufb50'<=c<='\ufeff' for c in ar)/max(1,len(ar))


def _script_score(txt):
    words=re.findall(r'[\u0621-\u064a]+',U.normalize('NFKC',txt))
    if not words:return 0
    return (sum(t.startswith('ال') and len(t)>=4 for t in words)-sum(t.endswith('لا') and len(t)>=4 for t in words))/len(words)


def _reverse_digits(txt):
    return re.sub(r'\d{2,}',lambda m:m.group()[::-1],txt)


def visual_block_candidate(block):
    """Candidate for PDFs storing presentation-forms in visual glyph order."""
    chars=[c for l in block.get('lines',()) for s in l['spans'] for c in s['chars']]
    groups=[]
    for c in sorted(chars,key=lambda it:(it['bbox'][1],-it['bbox'][0])):
        mid=(c['bbox'][1]+c['bbox'][3])/2;h=max(1,c['bbox'][3]-c['bbox'][1])
        group=None
        for g in groups:
            b=g[0]['bbox'];md=(b[1]+b[3])/2
            if abs(mid-md)<=min(3.5,.35*max(h,b[3]-b[1])):group=g;break
        if group is None:group=[];groups.append(group)
        group.append(c)
    groups.sort(key=lambda g:min(c['bbox'][1] for c in g))
    lines=[]
    for g in groups:
        seq=sorted(g,key=lambda c:(-c['bbox'][0],-c['bbox'][1]))
        visible=[c for c in seq if not (c['c'].isascii() and (c['c'].isdigit() or c['c'] in ':;') and c['bbox'][2]-c['bbox'][0]<.1)]
        text=_reverse_digits(''.join(c['c'] for c in visible))
        text=re.sub(r'(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{4})(?!\d)',
                    lambda m:f'{m[3]}/{m[2]}/{m[1]}',text)
        lines.append(text)
    return '\n'.join(lines)


def _rtl_disorder(chars):
    chars=[c for c in chars if c['bbox'][2]-c['bbox'][0]>.18 and c['c'].strip()]
    if len(chars)<10 or sum(_arabic(c['c']) for c in chars)<6:return False
    typical=max(2.0,median(c['bbox'][2]-c['bbox'][0] for c in chars))
    x=[(c['bbox'][0]+c['bbox'][2])/2 for c in chars]
    for i in range(1,len(chars)):
        if x[i]-x[i-1]>max(typical*5,19) and any(_arabic(c['c']) for c in chars[max(0,i-5):i]) and any(_arabic(c['c']) for c in chars[i:i+6]):return True
    return False


def _reorder_line(chars):
    ink=[(i,c) for i,c in enumerate(chars) if c['bbox'][2]-c['bbox'][0]>.18]
    if not ink:return ''.join(c['c'] for c in chars)
    groups={i:[c['c']] for i,c in ink}
    for i,c in enumerate(chars):
        if c['bbox'][2]-c['bbox'][0]>.18 or not c['c'].strip():continue
        owner=min(ink,key=lambda pair:abs(pair[1]['bbox'][0]-c['bbox'][0]))[0]
        if owner < i: groups[owner].append(c['c'])
        else: groups[owner].insert(0,c['c'])
    base=[(c['bbox'][0],c['bbox'][2],''.join(groups[i])) for i,c in ink]
    base.sort(key=lambda c:-(c[0]+c[1])/2)
    res=[];i=0
    while i<len(base):
        if base[i][2].isascii() and base[i][2].isdigit():
            j=i+1
            while j<len(base) and base[j][2].isascii() and base[j][2].isdigit():j+=1
            res.append(''.join(item[2] for item in reversed(base[i:j])));i=j;continue
        res.append(base[i][2].translate(str.maketrans('()',')(')));i+=1
    return ''.join(res)


def legacy_overlay(chars):
    """Very narrow v3 fallback for zero-advance Alef *after another Alef*.

    Not a Lam–Alef repair: don't run it on any line with trace-confirmed
    Lam–Alef changes. It is a conservative, positional v3 compatibility mode.
    """
    out=[];count=0;i=0
    while i<len(chars):
        c=chars[i];v=c['c'];w=c['bbox'][2]-c['bbox'][0]
        if i>0 and i+1<len(chars) and w<.17 and v in 'اأإآ' and chars[i+1]['c']=='ل' and chars[i-1]['c']=='ا':
            out.extend(['ل',v]);count+=1;i+=2;continue
        out.append(v);i+=1
    return ''.join(out),count


def _fix_geom_overlays(text,chars):
    n=sum(1 for i,c in enumerate(chars) if i and i+1<len(chars) and c['c'] in 'اأإآ' and c['bbox'][2]-c['bbox'][0]<.17 and chars[i-1]['c']=='ا' and chars[i+1]['c']=='ل')
    if n==0:return text
    return re.sub(r'ا([اأإآ])ل',lambda m:'ال'+m[1],text,count=n)


def repair_raw_block(rb,matcher, *, page_number, allow_visual=True, allow_geom=True, allow_legacy=True):
    """Attempt the smallest safe change; otherwise preserve the source block."""
    original='\n'.join(''.join(c['c'] for c in charlist(ln)) for ln in rb.get('lines',()))
    lig_edits=[]
    parts=[];geom=0;legacy=0;direction=0;synthetic_spaces=0
    if allow_visual and visual_presentation_fraction(original)>.35 and len(original)>=15:
        proposal=visual_block_candidate(rb)
        if proposal and _script_score(proposal)>_script_score(original)+.07:
            return proposal,{'strategy':'presentation_visual_order','confirmed_ligatures':0,'geom_lines':0,'direction_lines':0,'artificial_spaces':0,'legacy_overlays':0,'edits':[]}
    for ln in rb.get('lines',()):
        chars=charlist(ln)
        # Run trace verification first, before heuristic spatial sorting.
        fixed,edits=matcher.repair_line(ln,page_number=page_number)
        lig_edits.extend(edits)
        if not edits and allow_geom and reversed_run_candidate(chars):
            candidate=restore_visual_run(chars)
            if candidate is not None:
                fixed=candidate;direction+=1
        elif not edits and allow_geom and _rtl_disorder(chars):
            candidate=_reorder_line(chars)
            from collections import Counter
            def letterbag(s):return Counter(c for c in U.normalize('NFKC',s) if _arabic(c) or c.isdigit())
            a=letterbag(fixed);b=letterbag(candidate)
            difference=sum((a-b).values())+sum((b-a).values())
            if difference<=max(0.015*sum(a.values()),0.5):
                fixed=_fix_geom_overlays(candidate,chars)
                geom+=1
        elif not edits and allow_legacy:
            proposal,n=legacy_overlay(chars)
            if n:fixed=proposal;legacy+=n
        if not edits and not reversed_run_candidate(chars):
            cleaned,removed=remove_overlapping_artificial_spaces(chars)
            if removed and fixed==''.join(c['c'] for c in chars):
                fixed=cleaned;synthetic_spaces+=len(removed)
        parts.append(fixed)
    return '\n'.join(parts),{'strategy':'trace_ligature' if lig_edits else ('direction_reorder' if direction else ('spatial_reorder' if geom else ('legacy_overlay' if legacy else ('overlapping_spaces' if synthetic_spaces else 'unchanged')))),
                             'confirmed_ligatures':len(lig_edits),'geom_lines':geom,'direction_lines':direction,'artificial_spaces':synthetic_spaces,'legacy_overlays':legacy,'edits':lig_edits}
