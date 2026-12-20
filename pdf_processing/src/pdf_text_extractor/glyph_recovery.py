"""Font- and position-verified Arabic ligature recovery.

Only Unicode-defined Lam-Alef ligatures are interpreted. A possible error is
modified *only* if a corresponding glyph from get_texttrace() confirms the
ligature at the same font/baseline/rectangle. No word corpus, legal names,
textual replacement dictionary, or ground truth is involved.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import unicodedata as U

LAMALEF_PRESENTATION=frozenset(range(0xFEF5,0xFEFD)) # Unicode standard: isolated/final four Lam-Alef forms
ALEFS=frozenset('اأإآ')


@dataclass(frozen=True)
class Ligature:
    codepoint:int
    font:str
    bbox:tuple
    origin:tuple
    size:float
    glyph_id:int
    span_number:int
    adjoining_ink_alef:tuple|None=None  # (Unicode value, source trace bbox)


def scan_ligatures(page):
    """Inspect source glyphs; retain adjacent, independently inked Alefs.

    Some PDF library versions omit the independent Alef next to a ligature in
    rawdict. The trace supplies authoritative evidence needed to recover it.
    """
    traces=page.get_texttrace()
    out=[]
    # Font, glyph location, Unicode decomposition: no file-specific knowledge.
    all_glyphs=[]
    for sid,sp in enumerate(traces):
        for cp,gid,origin,bbox in sp['chars']:
            all_glyphs.append((cp,sp['font'],tuple(origin),tuple(bbox),float(sp['size']),gid,sid))
    for cp,font,origin,bbox,size,gid,sid in all_glyphs:
        if cp not in LAMALEF_PRESENTATION:continue
        neighbor=[]
        for other,ff,oo,bb,ss,gg,idx in all_glyphs:
            if ff!=font or other==cp and gg==gid and oo==origin:continue
            norm=U.normalize('NFKC',chr(other)) if other>=0 else ''
            if len(norm)!=1 or norm not in ALEFS:continue
            if bb[2]-bb[0] < max(.18,size*.025):continue
            if (abs(bb[0]-bbox[2]) <= max(.16,size*.055)
                    and abs(oo[1]-origin[1]) <= max(.2,size*.06)):
                neighbor.append((norm,bb))
        adjoining=neighbor[0] if len(neighbor)==1 else None
        out.append(Ligature(cp,font,bbox,origin,size,gid,sid,adjoining))
    return out


def _overlap(a,b):
    left=max(a[0],b[0]);top=max(a[1],b[1]);right=min(a[2],b[2]);bottom=min(a[3],b[3]);
    if right<=left or bottom<=top:return 0.0
    intersection=(right-left)*(bottom-top)
    amin=max((a[2]-a[0])*(a[3]-a[1]),1e-6)
    bmin=max((b[2]-b[0])*(b[3]-b[1]),1e-6)
    return intersection/min(amin,bmin)


class TraceLigatureMatcher:
    def __init__(self,ligatures):
        self.ligatures=ligatures
        self.by_font=defaultdict(list)
        for idx,l in enumerate(ligatures):self.by_font[l.font].append((idx,l))
        self.used=set()
        self.stats={'trace_ligature_glyphs':len(ligatures),'verified_ligature_fixes':0,
                    'ambiguous_pairs':0,'rejected_pairs':0,'unmatched_trace_ligatures':0,
                    'trace_standalone_alef_restored':0,'overlay_aleph_collapsed':0,
                    'ligature_without_raw_overlay':0}

    def repair_line(self, ln, page_number=None):
        """Repair only a visually confirmed ligature, retaining *ink* Alefs.

        MuPDF versions may return either [ink-Alef, overlay-Alef, Lam] or
        [ink-Alef, Lam]. The trace identifies the Lam-Alef glyph at Lam's
        rectangle, so we anchor there rather than requiring the overlay-Alef.
        This also handles a trace-backed ligature emitted in already logical
        [Lam, overlay-Alef] order. No document words or font names are used.
        """
        arr=[(ch,sp['font'],float(sp['size'])) for sp in ln['spans'] for ch in sp['chars']]
        # Unique trace ligature -> visible raw Lam. Do not trust the presence
        # of an 'Alef' in the raw stream to choose a ligature candidate.
        matches={}
        for i,(ch,font,size) in enumerate(arr):
            if ch['c']!='ل' or not self.by_font.get(font):continue
            tolerance=max(.14,size*.018)
            possibilities=[]
            for k,lig in self.by_font[font]:
                if k in self.used:continue
                a=lig.bbox;b=ch['bbox']
                if (abs(a[0]-b[0])<=tolerance and abs(a[2]-b[2])<=tolerance
                    and abs(lig.origin[1]-ch['origin'][1])<=max(tolerance,size*.05)
                    and _overlap(a,b)>.50):
                    parts=U.normalize('NFKC',chr(lig.codepoint))
                    if len(parts)==2 and parts[0]=='ل' and parts[1] in ALEFS:
                        possibilities.append((k,lig,parts))
            if len(possibilities)==1:
                k,lig,parts=possibilities[0]
                # The trace is authoritative for the printed ligature, but
                # a conflicting co-located Alef signals ambiguous extraction.
                # Do not silently choose between incompatible glyph evidence.
                neighbors=[]
                for j in (i-1,i+1):
                    if j<0 or j>=len(arr):continue
                    ov,ff,_=arr[j]
                    r=ov['bbox']
                    if (ff==font and ov['c'] in ALEFS
                        and (r[2]-r[0])<=tolerance
                        and abs(r[0]-ch['bbox'][2])<=tolerance):
                        neighbors.append(ov['c'])
                if any(c!=parts[1] for c in neighbors):
                    self.stats['rejected_pairs']+=1
                else:
                    matches[i]=(k,lig,parts)
            elif len(possibilities)>1:
                self.stats['ambiguous_pairs']+=1
        # A Lam can never correspond to two source trace ligatures.
        from collections import Counter
        ids=Counter(v[0] for v in matches.values())
        matches={i:v for i,v in matches.items() if ids[v[0]]==1}
        erased=set()
        for i,(k,lig,parts) in matches.items():
            # Remove *only* co-located, zero-advance Alef overlays. A visible
            # nonzero-width Alef before the glyph is a different real glyph
            # and must remain (e.g. alef + Lam-Alef = 'الا').
            _,font,size=arr[i]
            tolerance=max(.14,size*.018)
            for neighbor in (i-1,i+1):
                if neighbor<0 or neighbor>=len(arr):continue
                ch,ff,ss=arr[neighbor]
                if ch['c'] != parts[1] or ff!=font:continue
                rect=ch['bbox']; width=rect[2]-rect[0]
                if width<=tolerance and abs(rect[0]-arr[i][0]['bbox'][2])<=tolerance:
                    erased.add(neighbor)
        out=[];edits=[]
        for i,(ch,font,size) in enumerate(arr):
            if i in erased:continue
            if i in matches:
                k,lig,parts=matches[i]
                # A standalone Alef may be an independent ink glyph adjacent
                # to this ligature. If it exists in trace but is absent from
                # rawdict (MuPDF-version-dependent), recover it from trace.
                # Do not insert if a raw glyph already occupies its bbox.
                prefix=''
                if lig.adjoining_ink_alef is not None:
                    val,box=lig.adjoining_ink_alef
                    found=False
                    for j,(other,ff,_) in enumerate(arr):
                        if j==i or j in erased or ff!=font:continue
                        rect=other['bbox'];wid=rect[2]-rect[0]
                        if (wid>max(.18,size*.025) and
                                abs(rect[0]-box[0])<=max(.16,size*.04) and
                                abs(rect[2]-box[2])<=max(.16,size*.04) and
                                U.normalize('NFKC',other['c'])==val):
                            found=True;break
                    if not found:
                        prefix=val
                out.append(prefix+parts)
                self.stats['trace_standalone_alef_restored']+=int(bool(prefix))
                overlay_present=bool(i-1 in erased or i+1 in erased)
                self.stats['overlay_aleph_collapsed']+=int(overlay_present)
                self.stats['ligature_without_raw_overlay']+=int(not overlay_present)
                self.used.add(k)
                self.stats['verified_ligature_fixes']+=1
                edits.append({'page':page_number,'font':font,'glyph_id':lig.glyph_id,
                              'before':''.join(arr[j][0]['c'] for j in range(max(0,i-1),min(len(arr),i+2))),
                              'after':prefix+parts,'restored_visible_alef':bool(prefix),'removed_overlay_index':i-1 if i-1 in erased else (i+1 if i+1 in erased else None),
                              'bbox':[round(float(x),3) for x in lig.bbox],
                              'verified_by':'unique_trace_glyph_bbox_font_and_baseline'})
            else:out.append(ch['c'])
        return ''.join(out),edits

    def finalize(self):
        self.stats['unmatched_trace_ligatures']=len(self.ligatures)-len(self.used)
        return dict(self.stats)
