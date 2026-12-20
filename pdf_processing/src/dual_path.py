
"""One common page inventory for two *text acquisition* modes.

Digital route: evidence-based offline Python extraction (no language models).
VLM route: existing image OCR for only the pages needing it.
Both produce the legacy ocr_pages.jsonl contract consumed by structure/validator/chunker.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf

from pdf_ocr import OCRBatch, transcribe
from pdf_text_extractor.api import extract_pdf, ExtractionConfig
from pdf_text_extractor.route import assess_page


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2),encoding='utf-8')


def _write_jsonl(path: Path, rows: list[dict]):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')


def run(pdf: Path, out: Path, *, preference: str, get_vlm,
        batch_size: int, max_pages: int | None, dpi: int, refresh: bool = False,
        extractor_config: ExtractionConfig | None = None,
        table_pages: dict[int, dict] | None = None) -> Path:
    """Perform page-specific routing; never call an LM for digital text extraction.

    get_vlm is lazy: invoked only if a page requires VLM OCR.
    """
    if preference not in ('auto','digital','vlm'):
        raise ValueError('Unknown extraction route')
    extractor_config = extractor_config or ExtractionConfig()
    table_pages = table_pages or {}
    out.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as doc:
        if doc.needs_pass:raise ValueError('Password-protected PDF')
        total = min(doc.page_count,max_pages) if max_pages else doc.page_count
        if total < 1:raise ValueError('No pages selected')
        digital = None
        failures=[]
        if preference != 'vlm' and any(i not in table_pages for i in range(1, total+1)):
            try:
                # Source Baseline v1 examines whole document, but only chosen physical pages
                # are forwarded to the structure stage.
                digital = extract_pdf(pdf, extractor_config)
            except Exception as exc:
                failures.append({'stage':'digital_extraction','error_type':type(exc).__name__,
                                 'message':str(exc)})
                if preference == 'digital':raise
        rows=[]
        routes=[]
        dmap={x['page_number']:x for x in digital.pages} if digital else {}
        for i in range(1,total+1):
            if i in table_pages:
                rows.append(table_pages[i])
                routes.append({'page_number': i, 'route': 'table_vlm', 'recommendation': 'table_vlm',
                               'reason_codes': ['detected_table_grid'], 'review_flags': ['visual_table_review_required']})
                continue
            page=doc[i-1]
            extracted=dmap.get(i,{'page_number':i,'text':'','diagnostics':{}})
            meta=assess_page(page,extracted,preference=preference)
            if digital is None and preference == 'auto':
                meta['route']='vlm'
                meta['reason_codes'].append('python_extractor_failed')
            if preference == 'digital' and meta['recommendation'] == 'vlm':
                raise ValueError(f'Page {i} has no reliable digital text; forced digital mode cannot silently discard visible content: {meta["reason_codes"]}')
            routes.append(meta)
            if meta['route'] == 'digital':
                rows.append({'page_number':i,'text':extracted['text'],
                             'uncertain_fragments':[], 'source_method':'python_digital_text',
                             'source_page_number':i,
                             'extraction_review_flags':meta['review_flags']})
            else:
                rows.append(None)
        missing=[i+1 for i,r in enumerate(rows) if r is None]
        for start in range(0,len(missing),batch_size):
            wanted=missing[start:start+batch_size]
            # Include full requested page inventory in cache name to prevent stale reuse.
            name='ocr_fallback_'+'_'.join(f'{i:04d}' for i in wanted)+'.json'
            cache=out/name
            if cache.is_file() and not refresh:
                result=OCRBatch.model_validate_json(cache.read_text(encoding='utf-8'))
                got={p.page_number:p for p in result.pages}
                if set(got)!=set(wanted) or any(not p.text.strip() for p in got.values()):
                    raise ValueError(f'Incomplete cached fallback OCR in {cache}; use --refresh')
            else:
                images=[]
                for i in wanted:
                    pix=doc[i-1].get_pixmap(dpi=dpi,alpha=False)
                    images.append((i,pix.tobytes('jpeg',jpg_quality=92)))
                result=transcribe(get_vlm(), images)
                cache.write_text(result.model_dump_json(indent=2),encoding='utf-8')
                got={p.page_number:p for p in result.pages}
            for i in wanted:
                item=got[i]
                rows[i-1]={'page_number':i,'text':item.text,'uncertain_fragments':item.uncertain_fragments,
                           'source_method':'vlm_ocr','source_page_number':i}
        if any(r is None or r['page_number']!=i+1 for i,r in enumerate(rows)):
            raise RuntimeError('Page inventory incomplete')
    _write_jsonl(out/'ocr_pages.jsonl',rows)
    _write_json(out/'page_routing.json',{'schema':'pdf-page-routing-v1','preference':preference,
                                       'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
                                       'pages':routes,'errors':failures})
    if digital is not None:
        _write_jsonl(out/'digital_text_pages.jsonl',[
            {'page_number':x['page_number'],'text':x['text'],'diagnostics':x['diagnostics']}
            for x in digital.pages[:total]])
        _write_json(out/'text_extraction_report.json',{
            'source_pdf':str(pdf),'page_count':len(digital.pages),'font_diagnostics':digital.font_diagnostics,
            'configuration':digital.config,
            'page_diagnostics':[x['diagnostics'] for x in digital.pages[:total]],
            'warning':'Diagnostic counts are not CER/WER or independently verified accuracy'})
        if extractor_config.save_geometry:
            _write_json(out/'digital_geometry.json',[x for x in digital.geometry_records if x['page']<=total])
            _write_json(out/'digital_trace_edits.json',digital.trace_edits)
            _write_json(out/'digital_note_candidates.json',[
                {'page_number':x['page'],'notes':x.get('note_candidates',[])}
                for x in digital.geometry_records if x['page']<=total and x.get('note_candidates')])
    table_count = len(table_pages)
    print(f'Text acquired: digital={total-len(missing)-table_count} | VLM OCR={len(missing)} | '
          f'table pages={table_count} | physical pages={total}' if table_count else
          f'Text acquired: digital={total-len(missing)} | VLM OCR={len(missing)} | physical pages={total}')
    return out/'ocr_pages.jsonl'
