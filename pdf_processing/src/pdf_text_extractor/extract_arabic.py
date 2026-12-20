"""Arabic PDF Text Extractor v5 — offline, document-agnostic digital PDF text."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pymupdf
from .font_repair import repair_fonts
from .arabic_core import extract_document


def main(argv=None):
    p=argparse.ArgumentParser(description='Digital PDF Arabic text extraction (no OCR, no LLM, no external APIs)')
    p.add_argument('pdf',type=Path)
    p.add_argument('-o','--output',type=Path)
    p.add_argument('--mode',choices=['smart','baseline'],default='smart')
    p.add_argument('--no-font-repair',action='store_true')
    p.add_argument('--no-ligature-repair',action='store_true')
    p.add_argument('--no-legacy-overlay',action='store_true',help='Turn off unverified v3 zero-advance fallback (default is enabled for legacy PDFs)')
    p.add_argument('--no-normalize',action='store_true')
    p.add_argument('--layout',choices=['readable','preserve'],default='readable',help='Geometry-based readable lines or original block boundaries')
    p.add_argument('--save-geometry',action='store_true')
    p.add_argument('--save-repaired-pdf',action='store_true')
    p.add_argument('--report',type=Path)
    args=p.parse_args(argv)
    if not args.pdf.is_file():p.error(f'File not found: {args.pdf}')
    out=args.output or args.pdf.with_name(args.pdf.stem+'_recovered.txt')
    out.parent.mkdir(parents=True,exist_ok=True)
    with pymupdf.open(args.pdf) as doc:
        if doc.needs_pass:p.error('Password-locked PDF: decrypt first')
        font=repair_fonts(doc,enabled=not args.no_font_repair)
        text,pages,geometry,edits=extract_document(doc,mode=args.mode,
              repair_ligatures=not args.no_ligature_repair,
              allow_legacy=not args.no_legacy_overlay,
              save_geometry=args.save_geometry,normalize=not args.no_normalize,
              readable_layout=(args.layout=='readable'))
        out.write_text(text,encoding='utf-8')
        totals={k:sum(pg[k] for pg in pages) for k in ['trace_ligature_glyphs','verified_ligature_fixes','ambiguous_pairs','rejected_pairs',
             'unmatched_trace_ligatures','trace_standalone_alef_restored','overlay_aleph_collapsed','ligature_without_raw_overlay','spatial_line_reorders','visual_direction_reorders','artificial_spaces_removed','numeric_runs_reordered','verified_cross_fragment_brackets','page_note_candidates','legacy_overlays','presentation_visual_blocks','unmatched_text_blocks','replacement_chars','same_line_joins','punctuation_fixes','ambiguous_gaps','layout_fallback']}
        report={'source_pdf':str(args.pdf),'pages':len(doc),'mode':args.mode,'font_diagnostics':font,
                'totals':totals,'page_diagnostics':pages,'scope':'Digital PDFs with an extractable text layer; no OCR performed',
                'warning':'Diagnostics are not accuracy metrics. Check numeric references and tables against original PDF.'}
        rep=args.report or out.with_name(out.stem+'_report.json');rep.parent.mkdir(parents=True,exist_ok=True)
        rep.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        if args.save_geometry:
            np=out.with_name(out.stem+'_note_candidates.json')
            np.write_text(json.dumps([{'page':page['page'],'notes':page['note_candidates']} for page in geometry if page.get('note_candidates')],ensure_ascii=False,indent=2),encoding='utf-8')
            gp=out.with_name(out.stem+'_geometry.json')
            gp.write_text(json.dumps(geometry,ensure_ascii=False,indent=2),encoding='utf-8')
            ep=out.with_name(out.stem+'_trace_edits.json')
            ep.write_text(json.dumps(edits,ensure_ascii=False,indent=2),encoding='utf-8')
        if args.save_repaired_pdf:
            # Only CMap repairs are baked into the PDF; text corrections remain TXT/JSON.
            dest=out.with_name(out.stem+'_font_repaired.pdf')
            if dest.resolve()==args.pdf.resolve():p.error('Refusing to overwrite source PDF')
            doc.save(dest,garbage=4,deflate=True)
        print(f'Pages: {len(doc)}')
        print(f'Font mappings repaired: {font["repaired"]} (unsupported: {font["unsupported"]})')
        print(f'Trace-verified Lam–Alef fixes: {totals["verified_ligature_fixes"]} of {totals["trace_ligature_glyphs"]} glyphs')
        print(f'Independent Alefs restored from trace: {totals["trace_standalone_alef_restored"]} (decoder variants without raw overlay: {totals["ligature_without_raw_overlay"]})')
        print(f'Spatially reconstructed lines: {totals["spatial_line_reorders"]}; direction-reordered lines: {totals["visual_direction_reorders"]}')
        print(f'Inline geometric joins: {totals["same_line_joins"]}, punctuation moves: {totals["punctuation_fixes"]}, page fallbacks: {totals["layout_fallback"]}')
        print(f'Verified bracket repairs: {totals["verified_cross_fragment_brackets"]}; note candidates: {totals["page_note_candidates"]}')
        print(f'Geometry-verified numeric runs reordered: {totals["numeric_runs_reordered"]}')
        print(f'Overlapping artificial spaces removed: {totals["artificial_spaces_removed"]}')
        print(f'Legacy overlay fixes: {totals["legacy_overlays"]}')
        print(f'Visual-presentation blocks reconstructed: {totals["presentation_visual_blocks"]}')
        print(f'Text: {out}\nReport: {rep}')
        if not text.strip() or sum(pg['arabic_characters'] for pg in pages)<100:
            print('WARNING: Very little Arabic text. This may be a scanned or non-Arabic PDF; no OCR was run.')

if __name__=='__main__':main()
