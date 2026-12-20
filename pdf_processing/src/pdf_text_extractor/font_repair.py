"""Repair unambiguously broken ToUnicode CMaps from embedded digital-PDF fonts.

No font names, jurisdictions, spellings, or PDF-layout templates are assumed.
"""
from __future__ import annotations

import io
import re
import unicodedata as U
from collections import defaultdict
from fontTools.agl import toUnicode
from fontTools.ttLib import TTFont


def _gid_unicode(data: bytes) -> dict[int,str]:
    font=TTFont(io.BytesIO(data),lazy=False)
    try:
        glyphs=font.getGlyphOrder()
        cmap=font.getBestCmap() or {}
        by_name=defaultdict(list)
        for cp,glyph in cmap.items():by_name[glyph].append(cp)
        out={}
        for gid,name in enumerate(glyphs):
            cps=by_name.get(name,())
            if cps:
                cp=min(cps,key=lambda k:(0xFB50<=k<=0xFEFF,k))
                value=U.normalize('NFKC',chr(cp))
            else:value=U.normalize('NFKC',toUnicode(name))
            if value and '\ufffd' not in value:out[gid]=value
        return out
    finally:font.close()


def _new_cmap(mp):
    h=["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
       "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
       "/CMapName /Adobe-Identity-UCS def", "/CMapType 2 def",
       "1 begincodespacerange", "<0000> <FFFF>", "endcodespacerange"]
    entries=[f'<{cid:04X}> <{v.encode("utf-16-be").hex().upper()}>' for cid,v in sorted(mp.items()) if 0<=cid<=65535 and v]
    for i in range(0,len(entries),100):
        h+=[f'{len(entries[i:i+100])} beginbfchar',*entries[i:i+100],'endbfchar']
    h+=["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end"]
    return ('\n'.join(h)+'\n').encode('ascii')


def _cid_gid(doc,desc,largest_gid):
    typ,val=doc.xref_get_key(desc,'CIDToGIDMap')
    if typ=='name' and val=='/Identity':return {i:i for i in range(largest_gid)}
    if typ=='xref':
        buf=doc.xref_stream(int(val.split()[0]))
        return {i:int.from_bytes(buf[2*i:2*i+2],'big') for i in range(len(buf)//2)}
    return None


def repair_fonts(doc, enabled=True):
    metrics={'fonts_scanned':0,'damaged_detected':0,'repaired':0,'unsupported':0,'untouched':0,'repairs':[],'warnings':[]}
    seen=set()
    for pg in doc:
        for f in pg.get_fonts(full=True):
            xref,typ,name=f[0],f[2],f[3]
            if xref in seen:continue
            seen.add(xref);metrics['fonts_scanned']+=1
            key,ref=doc.xref_get_key(xref,'ToUnicode')
            if key!='xref':
                metrics['untouched']+=1
                metrics['warnings'].append(f'Font xref {xref}: missing ToUnicode; unsafe to infer')
                continue
            cmap_ref=int(ref.split()[0]);buf=doc.xref_stream(cmap_ref)
            if not re.search(rb'<[0-9A-Fa-f]{2,8}>\s*<>\s*',buf):
                metrics['untouched']+=1;continue
            metrics['damaged_detected']+=1
            if not enabled:continue
            try:
                if typ!='Type0':raise ValueError('font type is not composite Type0')
                _,r=doc.xref_get_key(xref,'DescendantFonts')
                match=re.search(r'(\d+)\s+0\s+R',r)
                if not match:raise ValueError('missing DescendantFonts')
                desc=int(match.group(1));font_bytes=doc.extract_font(xref)[3]
                if not font_bytes:raise ValueError('font is not embedded')
                gid=_gid_unicode(font_bytes)
                cid_gid=_cid_gid(doc,desc,max(gid,default=-1)+1)
                if cid_gid is None:raise ValueError('unsupported CIDToGIDMap')
                candidate={cid:gid[g] for cid,g in cid_gid.items() if g in gid}
                if sum(v.strip()!='' for v in candidate.values())<2:raise ValueError('insufficient glyph evidence')
                newref=doc.get_new_xref();doc.update_object(newref,'<<>>')
                doc.update_stream(newref,_new_cmap(candidate),compress=True)
                doc.xref_set_key(xref,'ToUnicode',f'{newref} 0 R')
                metrics['repaired']+=1;metrics['repairs'].append({'xref':xref,'font':name,'mappings':len(candidate)})
            except Exception as exc:
                metrics['unsupported']+=1
                metrics['warnings'].append(f'Font xref {xref} ({name}): {exc}')
    return metrics
