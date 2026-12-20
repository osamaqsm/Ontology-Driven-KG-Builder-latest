"""Generic offline extraction of Arabic digital PDFs, text layer only.

Designed for Arabic legal PDFs, but does not assume any particular law, page
layout, article numbering, company, font family or jurisdiction.
"""
from __future__ import annotations
import re
import unicodedata as U
from .glyph_recovery import scan_ligatures, TraceLigatureMatcher
from .layout_recovery import repair_raw_block
from .logical_layout import PhysicalLine, assemble_lines
from .numeric_direction import restore_numeric_slash_runs
from .bracket_geometry import repair_cross_fragment_brackets
from .note_layout import inspect_page_notes

CONTROLS=frozenset('\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff')
AR='\u0621-\u064a'


def normalize_text(s):
    # Join only word splits explicitly bridged by a Kashida (never guess a
    # missing consonant from a dictionary). Preserve text's logical content.
    s=re.sub(r'(?<=[\u0621-\u064a])ـ*\s+ـ+(?=[\u0621-\u064a])','',s)
    s=U.normalize('NFKC',s)
    s=''.join(c for c in s if c not in CONTROLS)
    s=s.replace('ـ','')
    # Bracket order is decided by physical glyph geometry in readable mode.
    # Never rewrite arbitrary ') ... (' spans; adjacent references can match.
    s=re.sub(r'(?<=\d)\s*/\s*(?=\d)','/',s)
    s=re.sub(r'[ \t]+',' ',s)
    s=re.sub(r' *\n *','\n',s)
    return re.sub(r'\n{3,}','\n\n',s).strip()


def _nearest_blocks(blocks,raw):
    """Position-based, 1:1 matching; never rely on unstable block indices."""
    raw=[r for r in raw if r.get('type')==0]
    free=set(range(len(raw)))
    for b in blocks:
        if b[6]!=0:continue
        if free:
            matches=[(sum(abs(b[j]-raw[k]['bbox'][j]) for j in range(4)),k) for k in free]
            diff,k=min(matches)
            height=b[3]-b[1]
            if diff<=max(4.0,0.03*height):
                free.remove(k)
                yield b,raw[k],diff
                continue
        yield b,None,None


def extract_document(doc,mode='smart',*,repair_ligatures=True,allow_legacy=True,
                     save_geometry=False,normalize=True,readable_layout=True):
    contents=[]; pages=[]; allblocks=[];all_edits=[]
    for page_idx,p in enumerate(doc,1):
        source_blocks=p.get_text('blocks',sort=True)
        raw=p.get_text('rawdict',sort=False)['blocks'] if mode=='smart' or save_geometry else []
        ligs=scan_ligatures(p) if mode=='smart' and repair_ligatures else []
        matcher=TraceLigatureMatcher(ligs)
        rendered=[];block_records=[];physical=[];n_lig=n_spatial=n_legacy=n_visual=unmatched=n_direction=n_artificial=0
        for b,rb,delta in _nearest_blocks(source_blocks,raw):
            old=b[4].strip();selected=old;strategy='original_block';edits=[]
            if mode=='smart' and rb is not None:
                proposal,record=repair_raw_block(rb,matcher,page_number=page_idx,allow_legacy=allow_legacy)
                strategy=record['strategy']
                n_lig+=record['confirmed_ligatures'];n_spatial+=record['geom_lines'];n_legacy+=record['legacy_overlays'];
                n_visual+=int(strategy=='presentation_visual_order');n_direction+=record.get('direction_lines',0);n_artificial+=record.get('artificial_spaces',0)
                edits=record['edits']
                if strategy!='unchanged':selected=proposal
            elif mode=='smart':unmatched+=1
            selected=normalize_text(selected) if normalize else selected
            if selected:rendered.append(selected)
            if readable_layout and rb is not None and strategy!='presentation_visual_order':
                rawlines=rb.get('lines',())
                splits=selected.split('\n')
                visible_raw=[rl for rl in rawlines if any(c['c'].strip() for sp in rl['spans'] for c in sp['chars'])]
                if len(splits)==len(visible_raw):
                    for il,rl in enumerate(visible_raw):
                        bbox=rl['bbox']
                        size=max([sp['size'] for sp in rl['spans']] or [max(1,bbox[3]-bbox[1])])
                        chars=[c for sp in rl['spans'] for c in sp['chars']]
                        physical.append(PhysicalLine(splits[il],tuple(bbox),float(size),b[5],chars))
                else:
                    physical.append(PhysicalLine(selected,tuple(b[:4]),max(1,b[3]-b[1]),b[5],[]))
            elif readable_layout and selected:
                physical.append(PhysicalLine(selected,tuple(b[:4]),max(1,b[3]-b[1]),b[5],[]))
            if save_geometry:block_records.append({'source_bbox':list(b[:4]),'match_bbox_distance':delta,'strategy':strategy,'text':selected,'trace_edits':edits})
            all_edits.extend(edits)
        layout_stats={'same_line_joins':0,'punctuation_fixes':0,'ambiguous_gaps':0,'layout_fallback':0}
        txt='\n\n'.join(rendered)
        if readable_layout and physical:
            txt,layout_stats=assemble_lines(physical)
            layout_stats['layout_fallback']=0
            # On pages with separate columns / headers, the geometry matcher
            # may see no supported inline joins and unresolved horizontal
            # gaps. Keep the original block order rather than silently
            # shuffling such columns. This uses document evidence only.
            if layout_stats['same_line_joins']==0 and layout_stats['ambiguous_gaps']>0:
                txt='\n\n'.join(rendered)
                layout_stats['layout_fallback']=1
                layout_stats['punctuation_fixes']=0
            else:
                txt=normalize_text(txt) if normalize else txt
        txt,numeric_edits=restore_numeric_slash_runs(p,txt) if mode=='smart' else (txt,[])
        txt,bracket_edits=repair_cross_fragment_brackets(p,txt) if mode=='smart' else (txt,[])
        page_notes=inspect_page_notes(p) if mode=='smart' else []
        contents.append(f'===== Page {page_idx} =====\n{txt}')
        stat=matcher.finalize()
        pages.append({'page':page_idx,'characters':len(txt),'arabic_characters':sum('\u0600'<=c<='\u06ff' for c in txt),
                      **stat,'spatial_line_reorders':n_spatial,'visual_direction_reorders':n_direction,'artificial_spaces_removed':n_artificial,'numeric_runs_reordered':len(numeric_edits),'verified_cross_fragment_brackets':len(bracket_edits),'page_note_candidates':len(page_notes),'legacy_overlays':n_legacy,
                      'presentation_visual_blocks':n_visual,'unmatched_text_blocks':unmatched,
                      **layout_stats,'replacement_chars':txt.count('\ufffd'),'control_chars':sum(c in CONTROLS for c in txt)})
        if save_geometry:allblocks.append({'page':page_idx,'blocks':block_records,'numeric_edits':numeric_edits,'bracket_edits':bracket_edits,'note_candidates':page_notes})
    text='\n\n'.join(contents)+'\n'
    return text,pages,allblocks,all_edits
