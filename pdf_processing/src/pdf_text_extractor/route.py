"""Document-independent, conservative page-level digital/OCR routing.

A PDF text layer is evidence of available text, not proof of correctness.
Failed checks select visual OCR (auto) or flag a review (forced digital).
No jurisdiction, article, law name, font name or dictionary is used.
"""
from __future__ import annotations

import unicodedata as ud


def _raster_coverage(page) -> float:
    """Union-free upper estimate of large raster images covering a page."""
    try:
        info = page.get_image_info(hashes=False, xrefs=False)
        area = float(page.rect.width * page.rect.height)
        if area <= 0:
            return 0.0
        return min(1.0, sum(max(0, (it['bbox'][2]-it['bbox'][0]) *
                                 (it['bbox'][3]-it['bbox'][1])) for it in info) / area)
    except (AttributeError, TypeError, ValueError, KeyError):
        return 0.0


def assess_page(page, extracted: dict, *, preference: str = 'auto') -> dict:
    """Return route + inspectable decisions. Relative checks, not OCR accuracy."""
    if preference not in ('auto','digital','vlm'):
        raise ValueError(f'Invalid extraction preference {preference!r}')
    body = extracted.get('text') or ''
    diag = extracted.get('diagnostics') or {}
    ink = [ch for ch in body if not ch.isspace()]
    meaningful = [ch for ch in body if ch.isalpha() or ch.isdigit()]
    unsafe = [ch for ch in body if ch == '\ufffd' or ud.category(ch) in ('Co', 'Cs', 'Cn')]
    controls = [ch for ch in body if ud.category(ch) == 'Cc' and ch not in '\n\t\r']
    words = [x for x in body.split() if any(c.isalpha() for c in x)]
    singleton_ratio = sum(len(x) == 1 for x in words) / max(1,len(words))
    coverage = _raster_coverage(page)
    has_drawings = False
    if not meaningful and coverage == 0:
        # Vector outlines may carry visible text with no selectable text layer.
        try: has_drawings = bool(page.get_drawings())
        except (AttributeError, ValueError): pass
    reasons=[]
    if not meaningful:
        if coverage > .10 or has_drawings:
            reasons.append('visible_graphics_but_no_extractable_text')
        else:
            reasons.append('blank_or_no_recognizable_content')
    if len(meaningful) >= 8 and len(unsafe) / len(meaningful) > .02:
        reasons.append('damaged_or_private_unicode_ratio')
    if len(meaningful) >= 20 and len(controls) / len(meaningful) > .02:
        reasons.append('unexpected_control_characters')
    if len(words) >= 30 and singleton_ratio > .65:
        reasons.append('suspiciously_fragmented_text')
    if coverage > .50 and len(meaningful) < 75:
        reasons.append('large_raster_with_sparse_text_overlay')
    doubtful = [s for s in reasons if s != 'blank_or_no_recognizable_content']
    route = ('digital' if not doubtful else 'vlm') if preference == 'auto' else preference
    if preference != 'auto':reasons.append('explicit_route_override')
    review=[]
    if diag.get('unmatched_text_blocks',0): review.append('unmatched_text_blocks')
    if diag.get('ambiguous_gaps',0): review.append('ambiguous_reading_order')
    if diag.get('layout_fallback',0): review.append('layout_fallback')
    if diag.get('ambiguous_pairs',0): review.append('ambiguous_ligature_pairs')
    if diag.get('replacement_chars',0): review.append('replacement_characters')
    return {'page_number': extracted['page_number'], 'route': route,
            'recommendation': 'vlm' if doubtful else 'digital',
            'reason_codes': reasons, 'review_flags': review,
            'indicators': {'meaningful_characters':len(meaningful), 'visible_characters':len(ink),
                           'unsafe_unicode_chars':len(unsafe), 'control_chars':len(controls),
                           'raster_coverage_upper_bound':round(coverage,4),
                           'singleton_word_fraction':round(singleton_ratio,4)}}
