"""Programmatic bridge to frozen Arabic Digital PDF Text Extractor Baseline v1.

No article parsing, language models, OCR, or document-specific replacements.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import pymupdf

from .arabic_core import extract_document
from .font_repair import repair_fonts

_MARKER = re.compile(r'(?m)^===== Page (\d+) =====\n')


@dataclass(frozen=True)
class ExtractionConfig:
    mode: str = 'smart'
    font_repair: bool = True
    ligature_repair: bool = True
    legacy_overlay: bool = True
    normalize: bool = True
    readable_layout: bool = True
    save_geometry: bool = True


@dataclass
class DigitalExtractionResult:
    pages: list[dict]
    font_diagnostics: dict
    geometry_records: list[dict] = field(default_factory=list)
    trace_edits: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def split_page_markers(text: str, count: int) -> list[str]:
    """Split only the extractor's own markers; fail closed on ambiguity."""
    matches = list(_MARKER.finditer(text))
    if len(matches) != count or [int(m.group(1)) for m in matches] != list(range(1, count + 1)):
        raise ValueError('Digital extraction produced an inconsistent page marker inventory')
    if text[:matches[0].start()].strip():
        raise ValueError('Unexpected digital extraction content before page 1')
    return [text[m.end(): matches[i+1].start() if i+1 < len(matches) else len(text)].strip()
            for i, m in enumerate(matches)]


def extract_pdf(path: str | Path, config: ExtractionConfig | None = None) -> DigitalExtractionResult:
    """Return page-preserving text, source evidence, warnings, and font diagnostics.

    Embedded ToUnicode repairs modify only the in-memory PyMuPDF document.
    Source PDF is never overwritten. Original Baseline v1 algorithms are used.
    """
    config = config or ExtractionConfig()
    if config.mode not in ('smart', 'baseline'):
        raise ValueError('Expected mode=smart or mode=baseline')
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError('Password-locked PDF: decrypt first')
        fonts = repair_fonts(doc, enabled=config.font_repair)
        full_text, diagnostics, geometry, edits = extract_document(
            doc, mode=config.mode, repair_ligatures=config.ligature_repair,
            allow_legacy=config.legacy_overlay, save_geometry=config.save_geometry,
            normalize=config.normalize, readable_layout=config.readable_layout)
        by_page = split_page_markers(full_text, len(doc))
        geo = {record['page']: record for record in geometry}
        pages = [{'page_number': n, 'text': body,
                  'diagnostics': diagnostics[n-1],
                  'geometry': geo.get(n)} for n, body in enumerate(by_page, 1)]
    return DigitalExtractionResult(pages, fonts, geometry, edits,
        config={'mode': config.mode, 'font_repair': config.font_repair,
                'ligature_repair': config.ligature_repair, 'legacy_overlay': config.legacy_overlay,
                'normalize': config.normalize, 'readable_layout': config.readable_layout,
                'save_geometry': config.save_geometry})
