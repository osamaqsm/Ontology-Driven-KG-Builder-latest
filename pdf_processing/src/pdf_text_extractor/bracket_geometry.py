"""Conservative parenthesis repair backed by physical glyph positions.

No content-specific regular expressions: parentheses and Unicode glyph geometry.
"""
from __future__ import annotations
from collections import Counter
import re
import unicodedata as U

def _bag(text):
    s=U.normalize('NFKC',text).replace('ـ','')
    return Counter(c for c in s if c.isalnum() or c=='/')

def repair_cross_fragment_brackets(page, text):
    # Include short visual line breaks, provided original *physical* glyphs
    # prove the closing/opening brackets form a reversed single-token pair.
    raw=page.get_text('rawdict',sort=False)
    lines=[]
    for b in raw['blocks']:
        if b.get('type')!=0:continue
        for ln in b['lines']:
            for sp in ln['spans']:
                for c in sp['chars']:
                    if c['c'].strip() and c['bbox'][2]-c['bbox'][0]>.12:
                        lines.append(c)
    modified=text;edits=[]
    # First gather glyph positions for candidate ')' to '(' intervals.
    closes=[c for c in lines if c['c']==')']
    opens=[c for c in lines if c['c']=='(']
    for m in list(re.finditer(r'\)([ \t\n]*)([^()\s]{1,32})([ \t\n]*)\(',text)):
        # Multiple references separated by conjunction/spaces are not one pair.
        if m[1] and m[3]:continue
        val=m[2]
        if len(val)<=2 and (m[1] or m[3]):continue
        if '\n' in m[1] and '\n' in m[3]:continue
        plausible=0
        for right in closes:
            for left in opens:
                x1=(right['bbox'][0]+right['bbox'][2])/2
                x0=(left['bbox'][0]+left['bbox'][2])/2
                if x1<=x0:continue
                lineh=max(right['bbox'][3]-right['bbox'][1],left['bbox'][3]-left['bbox'][1])
                if abs(right['origin'][1]-left['origin'][1])>max(1.2,.15*lineh):continue
                if x1-x0>max(10.,lineh*(len(val)+2)*.85):continue
                middle=[c['c'] for c in lines if c is not right and c is not left and
                        x0 <(c['bbox'][0]+c['bbox'][2])/2 < x1 and
                        abs(c['origin'][1]-right['origin'][1]) < max(1.2,.15*lineh)]
                if _bag(val)==_bag(''.join(middle)):
                    plausible+=1
                    if plausible>1:break
            if plausible>1:break
        if plausible==1:
            expected='('+val+')'
            if m[0] in modified:
                modified=modified.replace(m[0],expected,1)
                edits.append({'before':m[0],'after':expected,'verified_by':'glyph_bracket_positions_single_token'})
    return modified,edits
