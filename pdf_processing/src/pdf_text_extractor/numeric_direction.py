"""Use source ink geometry to restore visually ordered slash-number expressions.

No assumption that the expression is a date, statute, article or a particular
country's numbering convention: only physically observed numeric runs are used.
"""
from __future__ import annotations
import re
from statistics import median

def restore_numeric_slash_runs(page, text):
    # Visually ordered runs have ascending physical x positions. Their digits
    # remain LTR, but the surrounding RTL operator can reverse component order.
    glyphs=[]
    for b in page.get_text('rawdict',sort=False)['blocks']:
        if b.get('type')!=0:continue
        for line in b.get('lines',[]):
            for sp in line.get('spans',[]):
                for ch in sp.get('chars',[]):
                    box=ch['bbox']
                    if box[2]-box[0]>.18 and ch['c'].strip():
                        glyphs.append((ch['origin'][1],(box[0]+box[2])/2,ch['c'],sp['size'],box))
    bands=[]
    for g in sorted(glyphs,key=lambda v:v[0]):
        if bands and abs(g[0]-bands[-1][0][0])<=max(1.0, .17*g[3]):
            bands[-1].append(g)
        else:bands.append([g])
    edited=text;changes=[]
    for band in bands:
        seq=sorted(band,key=lambda g:g[1])
        # Split at intervening printed letters, not based on content vocabulary.
        runs=[];buf=[]
        for g in seq:
            if g[2].isdigit() or g[2]=='/':
                if buf and g[1]-buf[-1][1]>max(3.0,1.8*min(g[3],buf[-1][3])):
                    runs.append(buf);buf=[]
                buf.append(g)
            else:
                if buf:runs.append(buf);buf=[]
        if buf:runs.append(buf)
        for run in runs:
            physical=''.join(g[2] for g in run)
            # Only three or more components: shorter x/y ratios can be legal
            # article indices for which rearrangement is less defensible.
            if not re.fullmatch(r'[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}(?:/[0-9\u0660-\u0669\u06f0-\u06f9]{1,4}){2,}', physical):
                continue
            parts=physical.split('/');reversed_parts='/'.join(reversed(parts))
            if reversed_parts==physical:continue
            # Only replace exact standalone visible token *uniquely* found in
            # the page's recovered text, avoiding ambiguity across repeats.
            expression=r'(?<![0-9\u0660-\u0669\u06f0-\u06f9])'+re.escape(reversed_parts)+r'(?![0-9\u0660-\u0669\u06f0-\u06f9])'
            matched=list(re.finditer(expression,edited))
            if len(matched)==1 and physical not in edited:
                edited=re.sub(expression,lambda _:physical,edited,count=1)
                changes.append({'before':reversed_parts,'after':physical,'visible_bbox':[min(z[4][0] for z in run),min(z[4][1] for z in run),max(z[4][2] for z in run),max(z[4][3] for z in run)]})
    return edited, changes
