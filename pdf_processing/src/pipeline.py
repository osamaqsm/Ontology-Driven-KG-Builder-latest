"""Single-command workflow: PDF -> OCR -> document structure -> validated chunks.

No document-specific terms or hardcoded model IDs. Table grids take a separate
geometry-constrained visual path; other text uses the original pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from vlm_provider import VLM
from pdf_ocr import OCR_PROMPT
from dual_path import run as run_dualpath
from pdf_text_extractor.api import ExtractionConfig
from detect_structure import STRUCTURE_PROMPT, run as run_structure
from validate_patterns import validate
from chunk_articles import chunk
from generate_article_report import generate_report
from table_processing import (TABLE_PROMPT, assemble_tables, body_overrides, detect_layout,
                              extract_tables, table_chunks, validate_records)
from table_hierarchy import SCOPE_PROMPT, detect_scopes
from semantic_chunks import group_semantic_chunks
from source_identity import load_verified_source_metadata, apply_verified_identifiers


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def extractor_digest() -> str:
    # Cache identity includes the extractor implementation, not merely a version label.
    folder = Path(__file__).resolve().parent
    modules = sorted((folder / 'pdf_text_extractor').glob('*.py')) + [folder/'dual_path.py']
    h = hashlib.sha256()
    for module in modules:
        h.update(module.name.encode('utf-8'))
        h.update(module.read_bytes())
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def run(pdf: Path, out: Path, *, provider: str, model: str,
        stage: str = 'all', ocr_batch_size: int = 3, structure_batch_size: int = 2,
        max_pages: int | None = None, dpi: int = 200, refresh: bool = False,
        extraction: str = 'auto') -> dict:
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    if extraction not in ('auto', 'digital', 'vlm'):
        raise ValueError('Unknown extraction mode')
    if stage not in ('all', 'ocr', 'structure', 'chunk'):
        raise ValueError('Unknown stage')
    if ocr_batch_size <= 0 or structure_batch_size <= 0:
        raise ValueError('Batch sizes must be positive')
    if not 100 <= dpi <= 300:
        raise ValueError('DPI must be between 100 and 300')
    if max_pages is not None and max_pages <= 0:
        raise ValueError('Max pages must be positive')
    table_mode = os.getenv('PDF_TABLE_MODE', 'auto').strip().lower()
    if table_mode not in ('auto', 'off'):
        raise ValueError('PDF_TABLE_MODE must be auto or off')
    table_hierarchy = os.getenv('PDF_TABLE_HIERARCHY', 'on').strip().lower()
    if table_hierarchy not in ('on', 'off'):
        raise ValueError('PDF_TABLE_HIERARCHY must be on or off')
    hierarchy_enabled = table_mode == 'auto' and table_hierarchy == 'on'
    table_chunk_mode = os.getenv('PDF_TABLE_CHUNK_MODE', 'semantic').strip().lower()
    if table_chunk_mode not in ('semantic', 'row'):
        raise ValueError('PDF_TABLE_CHUNK_MODE must be semantic or row')
    semantic_enabled = hierarchy_enabled and table_chunk_mode == 'semantic'
    # The normal pipeline uses ONLY the PDF. Previously reviewed sidecars
    # are an explicit, opt-in compatibility path, never implicit input.
    reviewed_identity = os.getenv('PDF_REVIEWED_SOURCE_METADATA', 'off').strip().lower()
    if reviewed_identity not in ('on', 'off'):
        raise ValueError('PDF_REVIEWED_SOURCE_METADATA must be on or off')
    verified_sources = (load_verified_source_metadata(pdf)
                        if hierarchy_enabled and reviewed_identity == 'on' else [])
    cell_validation = os.getenv('PDF_CELL_VALIDATION', 'off').strip().lower()
    if cell_validation not in ('on', 'off'):
        raise ValueError('PDF_CELL_VALIDATION must be on or off')
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema': 'dual-path-pdf-chunking-v1', 'pdf_sha256': digest(pdf),
        'extraction': extraction, 'digital_extractor': 'baseline-v1',
        'extraction_source_sha256': extractor_digest(),
        'provider': provider, 'model': model, 'ocr_batch_size': ocr_batch_size,
        'structure_batch_size': structure_batch_size, 'max_pages': max_pages,
        'dpi': dpi, 'ocr_prompt_sha256': hashlib.sha256(OCR_PROMPT.encode()).hexdigest(),
        'structure_prompt_sha256': hashlib.sha256(STRUCTURE_PROMPT.encode()).hexdigest(),
        'table_mode': table_mode,
        'table_source_sha256': digest(Path(__file__).resolve().parent / 'table_processing.py'),
        'table_prompt_sha256': hashlib.sha256(TABLE_PROMPT.encode()).hexdigest()
    }
    if hierarchy_enabled:
        manifest['table_hierarchy'] = 'global-v1'
        manifest['table_scope_prompt_sha256'] = hashlib.sha256(SCOPE_PROMPT.encode()).hexdigest()
        manifest['table_hierarchy_source_sha256'] = digest(Path(__file__).resolve().parent / 'table_hierarchy.py')
    manifest_file = out / 'manifest.json'
    if manifest_file.exists():
        original = json.loads(manifest_file.read_text(encoding='utf-8'))
        if original != manifest:
            # An existing pre-dual-path output may still be revalidated/rechunked
            # offline without changing its OCR or structure cache.
            legacy_chunk = stage == 'chunk' and original.get('pdf_sha256') == manifest['pdf_sha256'] and \
                all(original.get(k) == manifest[k] for k in ('provider','model','ocr_batch_size',
                                  'structure_batch_size','max_pages','dpi'))
            if not legacy_chunk:
                raise ValueError('Output folder belongs to different PDF/settings/prompt version. Use a fresh --out folder.')
    else:
        write_json(manifest_file, manifest)
    vlm = None
    def get_vlm():
        nonlocal vlm
        if vlm is None:
            vlm = VLM(provider, model)
        return vlm
    raw_tables = None
    layout = []
    table_file = out / 'table_extraction.json'
    if stage in ('all', 'ocr'):
        if table_mode == 'auto':
            layout = detect_layout(pdf, max_pages)
            print(f'Table layout: {sum(len(p["grids"]) for p in layout)} grids on {len(layout)} pages')
            if layout:
                raw_tables = extract_tables(pdf, out, layout, get_vlm=get_vlm,
                                            dpi=dpi, provider=provider, model=model, refresh=refresh)
        if raw_tables is None and table_file.exists():
            raise ValueError('Unexpected old table extraction; use a new output folder.')
        run_dualpath(pdf, out, preference=extraction, get_vlm=get_vlm,
                     batch_size=ocr_batch_size, max_pages=max_pages, dpi=dpi,
                     refresh=refresh, extractor_config=ExtractionConfig(),
                     table_pages=body_overrides(raw_tables) if raw_tables else None)
    elif table_file.is_file():
        if table_mode != 'auto':
            raise ValueError('Table extraction exists but PDF_TABLE_MODE is off.')
        raw_tables = json.loads(table_file.read_text(encoding='utf-8'))
        validate_records(raw_tables)
        state = raw_tables['state']
        if state['pdf_sha256'] != digest(pdf) or state['provider'] != provider or state['model'] != model or state['dpi'] != dpi:
            raise ValueError('Table extraction does not belong to this PDF/configuration.')
        layout = state['layout']
        if state.get('prompt_sha256') != manifest['table_prompt_sha256']:
            print('Notice: cached table transcription uses a different prompt; a fresh full run '
                  'is needed to obtain new visual observations.')
        # Old v1.4 per-grid metadata is deliberately ignored by the baseline
        # assembly and the global scope inventory. Its transcription can be
        # reused when rechunking after verifying source/configuration.
    if stage in ('all', 'structure', 'chunk'):
        ocr = out / 'ocr_pages.jsonl'
        reviewed = out / 'ocr_pages_reviewed.jsonl'
        source = reviewed if reviewed.exists() else ocr
        if not source.is_file():
            raise FileNotFoundError('Run the OCR stage before structure/chunk.')
        pages = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
        if raw_tables:
            # A table page is a body-only projection, not raw page OCR.
            # Do not permit reviewed data to silently reinsert the table.
            expected = body_overrides(raw_tables)
            for p in pages:
                if p['page_number'] in expected and p['text'] != expected[p['page_number']]['text']:
                    raise ValueError('Table-page body projection changed; rerun table extraction.')
            if set(expected) != {p['page_number'] for p in pages if p.get('source_method') == 'table_vlm_body'}:
                raise ValueError('Table page inventory does not match OCR body projection.')
        elif any(p.get('source_method') == 'table_vlm_body' for p in pages):
            raise ValueError('Table extraction artifact is missing; do not lose table content.')
        has_body = any(p['text'].strip() for p in pages)
        regions = {p['page_number']: [t['bbox'] for t in p['grids']] for p in layout}
    if stage in ('all', 'structure'):
        if raw_tables and not has_body:
            # A table-only page never becomes a fabricated article/document chunk.
            state = {'ocr_sha256': digest(source), 'ocr_file': source.name,
                     'provider': provider, 'model': model, 'table_only': True}
            write_json(out / 'structure_events_raw.json', {
                'schema': 'document-structure-v2', 'source_manifest': state,
                'events': [], 'warnings': []})
            print('Linear structure detection skipped: table-only document.')
        else:
            run_structure(pdf, out, get_vlm(), structure_batch_size, dpi, refresh, table_regions=regions)
    if stage in ('all', 'chunk'):
        result = validate(out)
        write_json(out / 'validated_structure.json', result)
        if raw_tables and not has_body:
            chunks, audit, preamble = [], [], []
            tree = {'schema': 'document-tree-v2', 'status': 'draft_requires_pdf_review',
                    'document_titles': [], 'excluded_source_lines': [], 'containers': [], 'units': []}
        else:
            chunks, audit, preamble, pages, tree = chunk(out)
        cell_report = None
        tables = []
        if verified_sources and not raw_tables:
            raise ValueError('Reviewed source identities supplied, but no table sources detected.')
        if raw_tables:
            # Post-process a copy only. Original table_extraction.json/cache
            # stays unchanged, so disabling the experiment exactly restores
            # the baseline chunking path without new model calls.
            validation_file = out / 'cell_validation.json'
            if cell_validation == 'on':
                from cell_validation import validate_cells
                raw_tables, cell_report = validate_cells(pdf, raw_tables)
                validate_records(raw_tables)
                write_json(validation_file, cell_report)
                print(f'Cell validation: {cell_report["relocations"]} relocations | '
                      f'{cell_report["review_required"]} review flags')
                audit.extend({'type': 'table_cell_validation_review', 'severity': 'medium', **event}
                             for event in cell_report['events']
                             if event['action'] != 'relocated_numeric_fragment')
            elif validation_file.exists():
                # Avoid a stale report when explicitly rechunking with off.
                write_json(validation_file, {'schema': 'table-cell-validation-v1', 'mode': 'off'})
            tables, table_audit = assemble_tables(raw_tables)
            rows = table_chunks(tables)
            scopes = []
            if hierarchy_enabled:
                scopes, scope_audit = detect_scopes(
                    out, raw_tables, tables, rows, chunks, result, get_vlm=get_vlm,
                    provider=provider, model=model, refresh=refresh, pdf=pdf)
                if verified_sources:
                    scope_audit = apply_verified_identifiers(scopes, [*rows, *chunks],
                                                             scope_audit, verified_sources)
                    write_json(out / 'table_scopes.json', {
                        'schema': 'global-table-scopes-v1', 'scopes': scopes,
                        'warnings': scope_audit, 'metadata_source': pdf.with_suffix('.sources.json').name})
                    print(f'Reviewed source identities: {len(verified_sources)} confirmed from metadata')
                audit.extend(scope_audit)
                tree['table_scopes'] = scopes
                body_context = {c['chunk_id']: c['source_context']['source_scope_id']
                                for c in chunks if c.get('source_context', {}).get('source_scope_id')}
                for unit in tree['units']:
                    if unit['chunk_id'] in body_context:
                        unit['source_scope_id'] = body_context[unit['chunk_id']]
            elif (out / 'table_scopes.json').exists():
                write_json(out / 'table_scopes.json', {'schema': 'global-table-scopes-v1',
                           'mode': 'off', 'scopes': [], 'warnings': []})
            write_json(out / 'tables.json', tables)
            write_json(out / 'table_chunks.json', rows)
            audit.extend(table_audit)
            tree['tables'] = [{'table_id': t['table_id'], 'label': t['title'],
                               'source_pages': t['source_pages'], 'rows': len(t['rows']),
                               **({'source_scope_ids': t['source_scope_ids']} if 'source_scope_ids' in t else {})} for t in tables]
            tree['table_page_furniture'] = [{'page': p['page_number'], 'text': p['page_furniture']}
                                             for p in raw_tables['pages']]
            tree['units'].extend({'chunk_id': c['chunk_id'], 'label': c['unit_label'],
                                  'container_path': c['container_path'],
                                  **({'source_scope_id': c['source_context']['source_scope_id']}
                                     if c.get('source_context', {}).get('source_scope_id') else {})} for c in rows)
            chunks.extend(rows)
            # Keep stable order inside each branch. On a mixed page only page-level
            # ordering is guaranteed; source cell boxes provide precise evidence.
            chunks.sort(key=lambda c: (c.get('start_page') or 0, bool(c.get('table_id'))))
            print(f'Table chunks: {sum(c["unit_type"] == "table_row" for c in rows)} data rows, '
                  f'{sum(c["unit_type"] == "table_context" for c in rows)} spanning context rows, '
                  f'{sum(c["unit_type"] == "table_notes" for c in rows)} notes blocks '
                  f'in {len(tables)} tables')

        # The output-only semantic representation never changes the scope
        # detection cache or the detailed row/cell transcript.
        detailed_chunks = chunks
        if semantic_enabled:
            chunks, semantic_map, semantic_audit = group_semantic_chunks(detailed_chunks, tables)
            audit.extend(semantic_audit)
            write_json(out / 'article_chunks_detailed.json', detailed_chunks)
            write_json(out / 'semantic_chunk_map.json', {'schema': 'semantic-chunk-map-v1',
                       'mode': 'semantic', 'chunks': semantic_map})
            tree['semantic_units'] = semantic_map
            print(f'Semantic chunks: {len(detailed_chunks)} detailed units -> {len(chunks)} final chunks')
        elif (out / 'semantic_chunk_map.json').exists():
            write_json(out / 'semantic_chunk_map.json', {'schema': 'semantic-chunk-map-v1',
                       'mode': 'row', 'chunks': []})
            write_json(out / 'article_chunks_detailed.json', detailed_chunks)
        write_json(out / 'article_chunks.json', chunks)
        write_json(out / 'document_tree.json', tree)
        write_json(out / 'chunking_audit.json', {
            'quality': 'DRAFT — OCR and visual structure require source review',
            'pages_processed': [pages[0]['page_number'], pages[-1]['page_number']],
            'chunk_count': len(chunks), 'warnings': audit, 'preamble': preamble,
            **({'semantic_chunk_schema': 'semantic-unit-chunk-v1',
                'detailed_chunk_count': len(detailed_chunks),
                'semantic_builder_sha256': digest(Path(__file__).resolve().parent / 'semantic_chunks.py')}
               if semantic_enabled else {}),
            **({'cell_validation': {
                'mode': 'on', 'relocations': cell_report['relocations'],
                'review_required': cell_report['review_required'],
                'tables_skipped': cell_report['tables_skipped'],
                'report_file': 'cell_validation.json'}} if cell_report is not None else {}),
            **({'table_chunk_schema': 'compact-table-chunk-v2',
                'table_chunk_builder_sha256': digest(Path(__file__).resolve().parent / 'table_processing.py')}
               if raw_tables else {}),
        })
        path = generate_report(out)
        print(f'Chunks: {len(chunks)} | definitions: {sum(len(x["definitions"]) for x in detailed_chunks)} | '
              f'subitems: {sum(len(x["subitems"]) for x in detailed_chunks)} | warnings: {len(audit)}')
        print(f'Review HTML: {path}')
        return {'chunks': len(chunks), 'warnings': len(audit)}
    return {'stage': stage, 'out': str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path, help='Any readable PDF; no filename assumptions')
    parser.add_argument('--out', type=Path, required=True, help='New output directory for this run')
    parser.add_argument('--provider', required=True, choices=('openai', 'gemini'))
    parser.add_argument('--model', required=True, help='Exact provider model ID; not hardcoded')
    parser.add_argument('--stage', choices=('all', 'ocr', 'structure', 'chunk'), default='all')
    parser.add_argument('--extraction', choices=('auto','digital','vlm'), default='auto',
                        help='ordinary-text route only: auto, digital, or vlm. Detected table grids use the separate visual table path unless PDF_TABLE_MODE=off.')
    parser.add_argument('--ocr-batch-size', type=int, default=3)
    parser.add_argument('--structure-batch-size', type=int, default=2)
    parser.add_argument('--max-pages', type=int)
    parser.add_argument('--dpi', type=int, default=200)
    parser.add_argument('--refresh', action='store_true', help='Re-run paid calls even if cached')
    a = parser.parse_args()
    run(a.pdf, a.out, provider=a.provider, model=a.model, stage=a.stage,
        ocr_batch_size=a.ocr_batch_size, structure_batch_size=a.structure_batch_size,
        max_pages=a.max_pages, dpi=a.dpi, refresh=a.refresh, extraction=a.extraction)


if __name__ == '__main__':
    main()
