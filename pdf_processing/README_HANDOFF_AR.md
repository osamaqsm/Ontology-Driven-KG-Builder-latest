# KG-builder — PDF Processing handoff (restored dual-path baseline)

هذه نسخة **بدون Hybrid V1** من وحدة معالجة الـPDF القانونية العربية. انقل المجلد `pdf_processing/` كوحدة مستقلة للمشروع الأكبر. لا تحاول تشغيل الملفات منفصلة بدون الحفاظ على المسارات المطلوبة.

## البنية

```text
KG-builder/
└─ pdf_processing/
   ├─ run.sh
   ├─ requirements.txt
   ├─ src/
   │  ├─ pipeline.py                  # CLI + orchestration
   │  ├─ dual_path.py                 # per-page routing + common acquired-text contract
   │  ├─ pdf_ocr.py                   # image OCR via VLM
   │  ├─ vlm_provider.py              # Gemini/OpenAI adapter
   │  ├─ detect_structure.py          # source-anchored VLM structure observations
   │  ├─ validate_patterns.py         # offline grounding validation
   │  ├─ structural_recovery.py       # conservative virtual line/heading recovery
   │  ├─ chunk_articles.py            # article-based chunking
   │  ├─ generate_article_report.py   # HTML presentation
   │  └─ pdf_text_extractor/
   │     ├─ __init__.py
   │     ├─ api.py                     # ExtractionConfig / extract_pdf
   │     ├─ route.py                   # assess_page
   │     ├─ arabic_core.py
   │     ├─ bracket_geometry.py
   │     ├─ direction_recovery.py
   │     ├─ extract_arabic.py          # optional standalone CLI
   │     ├─ font_repair.py
   │     ├─ glyph_recovery.py
   │     ├─ layout_recovery.py
   │     ├─ logical_layout.py
   │     ├─ note_layout.py
   │     └─ numeric_direction.py
   ├─ tests/
   │  └─ test_handoff.py              # optional, keep for regression
   ├─ input/
   └─ outputs/
```

Main source: 9 top-level Python files + 13 digital-extractor package files = **22 Python files**. In addition `run.sh`, `requirements.txt`. Tests are **strongly recommended** but not mandatory at runtime.

## التشغيل

From `pdf_processing/`:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
# Export Gemini key in your terminal only (never include the key in code or project files):
export GEMINI_API_KEY="YOUR_KEY"
bash run.sh input/my_law.pdf --provider gemini --model gemini-3.5-flash-lite --out outputs/run1 --extraction auto --stage all
```

`auto` = digital or VLM OCR according to the route; `digital` = only Python extraction; `vlm` = only image OCR. No Hybrid comparison, VLM Judge or auto-resolving discrepant OCR.

`stage=ocr` acquires text, `stage=structure` uses VLM to discover legal structure from images + OCR lines, `stage=chunk` performs offline validation and chunking, `stage=all` does all stages. Each stage with same `--out` and identical settings. Use fresh `--out` when changing PDF, settings, code or model to avoid manifest conflicts.

## Output contract

`ocr_pages.jsonl` is the bridge between two acquisition paths. Its historical name doesn't imply Digital uses OCR.

Core output files: `manifest.json`, `page_routing.json`, `ocr_pages.jsonl`, `structure_events_raw.json`, `validated_structure.json`, `document_tree.json`, `article_chunks.json`, `chunking_audit.json`, and `article_chunks_report.html`. Optional digital diagnostics include `digital_text_pages.jsonl`, `text_extraction_report.json`, `digital_geometry.json`, `digital_trace_edits.json` and `digital_note_candidates.json`.

No Ontology or KG code in this module. Final output is **draft legal chunks** with source pages and evidence spans; later KG entities and triples must not be treated as verified before source review.

## Provenance and implementation notes

The original Arabic PDF extraction algorithms were copied from the uploaded source code. To package them under `src/pdf_text_extractor/`, only intra-package imports were converted from `from x import` to `from .x import`. The original integration `api.py` and `route.py` were restored from their prior Project-file contents. The existing (post-Hybrid-rollback) `src/` orchestration files were copied unchanged.

Tests in this handoff are minimal **offline smoke tests**, not the full original source project's unit tests. Preserve the original full `tests/` directory as well if you have it available locally.

## Verification performed here

- 22 Python files compiled.
- Standalone `python src/pipeline.py --help` loads.
- 3/3 offline smoke tests passed.
- Two `--extraction auto --stage ocr` real PDF runs succeeded: 3 pages Jordanian and 5 pages Saudi, all routed Digital. No provider API was called.
- Does NOT prove live provider availability or complete correctness on arbitrary scanned/legal PDFs.

Read [`PROMPT_FOR_KG_BUILDER.md`](./PROMPT_FOR_KG_BUILDER.md) and paste its full text into the destination KG-builder conversation.
