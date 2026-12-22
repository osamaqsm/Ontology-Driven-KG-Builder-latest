"""Optional conservative verification of native PDF cell evidence.

Never replace VLM transcription with extracted PDF prose. A standalone misplaced
numeric fragment may be relocated only when native geometry supports precisely
one destination and the existing destination text independently matches it.
The original visual extraction remains immutable. No model calls.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import unicodedata

import pymupdf


# Numeric fragments only; no table-, language- or domain-specific vocabulary.
_NUMBER = re.compile(r"[+\-−]?\d+(?:[.,٫٬/⁄]\d+)*(?:[%٪])?")

def _numbers(text: str) -> list[str]:
    return _NUMBER.findall(text)

def _words(text: str) -> set[str]:
    # Ignore combining marks for comparison only. Never rewrite source text.
    return {
        word for word in re.findall(r"[^\W\d_]+", "".join(
            c for c in unicodedata.normalize("NFKC", text).casefold()
            if not unicodedata.category(c).startswith("M")
        )) if len(word) > 1
    }

def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return all(abs(x - y) <= 0.5 for x, y in zip(a, b))

def _matches(native, grid: dict) -> bool:
    return (
        native.row_count == grid["row_count"]
        and native.col_count == grid["col_count"]
        and _close(native.bbox, grid["bbox"])
        and all(_close(box, expected)
                for row, saved in zip(native.rows, grid["cell_bboxes"])
                for box, expected in zip(row.cells, saved))
    )

def _adjacent(a, b) -> bool:
    if a is None or b is None:
        return False
    return (abs(a[1] - b[1]) <= 0.5 and abs(a[3] - b[3]) <= 0.5
            and (abs(a[2] - b[0]) <= 0.5 or abs(b[2] - a[0]) <= 0.5))

def _review_row(values: list[str], native: list[str | None],
                native_logical: list[str], boxes: list, *, is_header: bool,
                row_identifier: str | None) -> tuple[list[str], list[dict]]:
    """Check occupancy; repair only an independently supported unique move."""
    source = [i for i, (v, n, b) in enumerate(zip(values, native, boxes))
              if b is not None and v.strip() and not (n or "").strip()]
    missing = [i for i, (v, n, b) in enumerate(zip(values, native, boxes))
               if b is not None and not v.strip() and (n or "").strip()]
    if not source and not missing:
        return values, []
    # Without native words anywhere in the row there is no usable evidence.
    if not any((n or "").strip() for n in native):
        return values, []
    if len(source) == 1 and not missing and not is_header:
        origin = source[0]
        token = values[origin].strip()
        # A [possibly scanned] blank on its own is NOT evidence to delete text.
        # Require a standalone numeric fragment and unique native location.
        locations = [i for i, n in enumerate(native) if token in _numbers(n or "")]
        if (_NUMBER.fullmatch(token) and token != (row_identifier or "").strip()
                and len(locations) == 1):
            dest = locations[0]
            old = values[dest]
            evidence_words = _words(native_logical[dest])
            old_words = _words(old)
            overlap = old_words & evidence_words
            # Require a genuine neighboring physical cell and a second textual
            # anchor. Restrict to cells with exactly one native numeric token
            # and no other VLM number, so placement inside text is unambiguous.
            # Merged/unavailable slots are never repaired.
            if (abs(dest - origin) == 1 and all(b is not None for b in boxes)
                    and _adjacent(boxes[origin], boxes[dest])
                    and old.strip() and old.strip() != (row_identifier or "").strip()
                    and "[UNCLEAR]" not in old
                    and not _numbers(old)
                    and _numbers(native[dest] or "") == [token]
                    and len(overlap) >= 2 and len(overlap) * 2 >= len(old_words)
                    and sum(bool(v.strip() and (n or "").strip())
                            for v, n in zip(values, native)) >= 2):
                after = list(values)
                after[origin] = ""
                # Separate the relocated literal from preserved VLM text.
                # Copy it exactly as transcribed, without numeric interpretation.
                after[dest] = token + "\n" + old
                return after, [{
                    "action": "relocated_numeric_fragment",
                    "from_column": origin + 1, "to_column": dest + 1,
                    "fragment": token,
                    "before": {"source": values[origin], "destination": old},
                    "after": {"source": "", "destination": after[dest]},
                    "native_source": native[origin] or "",
                    "native_destination": native[dest],
                    "source_bbox": boxes[origin], "destination_bbox": boxes[dest],
                }]
    # Uncertain discrepancies are evidence for review, not edits.
    return values, [{
        "action": "review_required",
        "vlm_nonempty_native_empty": [i+1 for i in source],
        "vlm_empty_native_nonempty": [i+1 for i in missing],
        "message": "Native text occupancy and visual transcription differ; no change made.",
    }]


def validate_cells(pdf: Path, raw: dict) -> tuple[dict, dict]:
    """Return a corrected copy plus a separate audit. Works on cached VLM data."""
    result = deepcopy(raw)
    report = {"schema": "table-cell-validation-v1", "mode": "on",
              "tables_checked": 0, "tables_skipped": 0, "rows_checked": 0,
              "rows_without_native_text": 0, "relocations": 0,
              "review_required": 0, "events": []}
    with pymupdf.open(pdf) as doc:
        for record, layout in zip(result["pages"], result["state"]["layout"]):
            number = record["page_number"]
            page = doc[number - 1]
            found = page.find_tables().tables
            for table, grid in zip(record["tables"], layout["grids"]):
                base = {"page": number, "table_index": grid["table_index"]}
                matches = [native for native in found if _matches(native, grid)]
                if len(matches) != 1:
                    report["tables_skipped"] += 1
                    report["events"].append({**base, "action": "table_skipped",
                        "message": "Native cell geometry could not be uniquely matched."})
                    continue
                # PyMuPDF table extraction preserves physical cell placement
                # and the displayed order of numbers even in RTL geometries.
                # get_textbox is used separately for logical word anchors.
                native_rows = matches[0].extract()
                if len(native_rows) != grid["row_count"] or any(
                        len(row) != grid["col_count"] for row in native_rows):
                    report["tables_skipped"] += 1
                    report["events"].append({**base, "action": "table_skipped",
                        "message": "Native text does not match source grid dimensions."})
                    continue
                report["tables_checked"] += 1
                for row, native, boxes in zip(table["rows"], native_rows, grid["cell_bboxes"]):
                    if not any((n or "").strip() for n in native):
                        report["rows_without_native_text"] += 1
                        continue
                    report["rows_checked"] += 1
                    logical = [page.get_textbox(box) if box is not None else "" for box in boxes]
                    row["cells"], events = _review_row(
                        row["cells"], native, logical, boxes,
                        is_header=row["row_index"] in table["header_rows"],
                        row_identifier=row["row_identifier"])
                    for event in events:
                        if event["action"] == "relocated_numeric_fragment":
                            report["relocations"] += 1
                        else:
                            report["review_required"] += 1
                        report["events"].append({**base, "physical_row_index": row["row_index"],
                            "source_row_identifier": row["row_identifier"], **event})
    return result, report
