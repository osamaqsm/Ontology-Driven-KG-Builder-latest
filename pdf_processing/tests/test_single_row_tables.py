"""Offline tests for one-row table candidates and table-linked outside-grid notes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
from table_processing import TablePage, assemble_tables, detect_layout, table_chunks


def make_pdf(path: Path, *, second_widths=(50, 150, 250), standalone=False, ordinary_body=False):
    """Real PDF vector grid; no document-specific vocabulary."""
    with pymupdf.open() as doc:
        rows_per_page = [1] if standalone else [2, 1]
        for i, n in enumerate(rows_per_page):
            page = doc.new_page()
            xs = second_widths if i or standalone else (50, 150, 250)
            y0 = 100
            for x in xs:
                page.draw_line((x, y0), (x, y0+30*n))
            for k in range(n+1):
                page.draw_line((xs[0], y0+30*k), (xs[-1], y0+30*k))
            for j in range(n):
                values = ["Name", "Value"] if not standalone and i == 0 and j == 0 else (["Beta", "14"] if i else ["Alpha", "12"])
                for x, value in zip(xs, values):
                    page.insert_text((x+4, y0+20+30*j), value)
            if n == 1:
                page.insert_text((50, 180), "Notes: Apply only when the stated condition holds.")
                if ordinary_body:
                    page.insert_text((50, 220), "Section X")
                    page.insert_text((50, 240), "Unrelated body prose.")
        doc.save(path)


def record(page_num, rows, *, continues=False, title=None, identifier=None, headers=None, notes="", body=""):
    return TablePage.model_validate({
        "page_number": page_num, "body_text": body, "page_furniture": [],
        "uncertain_fragments": [], "tables": [{
            "table_index": 1, "table_identifier": identifier, "title": title,
            "context_lines": [], "continues_previous": continues,
            "header_rows": headers or [], "notes_text": notes, "warnings": [],
            "rows": [{"row_index": i, "row_identifier": None, "cells": values}
                     for i, values in enumerate(rows, 1)]
        }]
    })


class SingleRowTables(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / "sample.pdf"
        make_pdf(self.file)
        self.records = [
            record(1, [["Name", "Value"], ["Alpha", "12"]], title="Table A", identifier="A", headers=[1]),
            record(2, [["Beta", "14"]], continues=True,
                   notes="Notes: Apply only when the stated condition holds."),
        ]

    def raw(self, records=None, pdf=None):
        pdf = self.file if pdf is None else pdf
        return {"schema": "geometry-table-extraction-v1",
                "state": {"layout": detect_layout(pdf)},
                "pages": [r.model_dump() for r in (self.records if records is None else records)]}

    def test_detect_one_row(self):
        self.assertEqual([(g["row_count"], g["col_count"]) for p in detect_layout(self.file)
                          for g in p["grids"]], [(2, 2), (1, 2)])

    def test_merge_continuation_and_inherit_headers(self):
        tables, _ = assemble_tables(self.raw())
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["source_pages"], [1, 2])
        chunks = table_chunks(tables)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[1]["cells"][0]["column_headers"], ["Name"])
        self.assertEqual(chunks[1]["cells"][1]["column_headers"], ["Value"])
        self.assertEqual(chunks[1]["row_index"], 2)

    def test_separate_notes_once(self):
        tables, _ = assemble_tables(self.raw())
        chunks = table_chunks(tables)
        self.assertEqual([c["unit_type"] for c in chunks], ["table_row", "table_row", "table_notes"])
        notes = self.records[1].tables[0].notes_text
        self.assertEqual(sum(notes in c["text"] for c in chunks), 1)
        self.assertEqual(chunks[2]["source_pages"], [2])
        self.assertEqual(chunks[2]["table_id"], chunks[1]["table_id"])
        self.assertEqual(chunks[2]["cells"], [])
        self.assertEqual(chunks[2]["row_index"], None)

    def test_same_geometry_no_automatic_merge(self):
        self.records[1].tables[0].continues_previous = False
        tables, _ = assemble_tables(self.raw())
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[1]["source_pages"], [2])
        self.assertFalse(tables[1]["header_mapping_resolved"])

    def test_different_geometry_refuses_claim(self):
        file = self.root / "different.pdf"
        make_pdf(file, second_widths=(50, 180, 250))
        tables, warnings = assemble_tables(self.raw(pdf=file))
        self.assertEqual(len(tables), 2)
        self.assertTrue(any(w["type"] == "table_continuation_review" for w in warnings))

    def test_different_explicit_title_refuses_claim(self):
        self.records[1].tables[0].title = "Table B"
        tables, warnings = assemble_tables(self.raw())
        self.assertEqual(len(tables), 2)
        self.assertTrue(any(w["type"] == "table_continuation_review" for w in warnings))

    def test_standalone_one_row_survives(self):
        file = self.root / "single.pdf"
        make_pdf(file, standalone=True)
        rec = record(1, [["Alpha", "12"]], notes="Notes")
        tables, _ = assemble_tables(self.raw(records=[rec], pdf=file))
        chunks = table_chunks(tables)
        self.assertEqual(len(tables), 1)
        self.assertEqual([c["unit_type"] for c in chunks], ["table_row", "table_notes"])
        self.assertFalse(tables[0]["header_mapping_resolved"])

    def test_single_cell_box_not_table(self):
        path = self.root / "box.pdf"
        with pymupdf.open() as doc:
            p = doc.new_page()
            p.draw_rect((50,50,150,80))
            p.insert_text((55,70), "Heading")
            doc.save(path)
        self.assertEqual(detect_layout(path), [])

    def test_complete_mocked_pipeline(self):
        responses = iter(self.records)
        class FakeVLM:
            calls = 0
            def parse(self, *, system, content, schema, max_tokens):
                assert schema is TablePage, "Unexpected extra structure call for notes-only remainder"
                self.calls += 1
                return next(responses)
        fake = FakeVLM()
        out = self.root / "run"
        with patch.dict(os.environ, {"PDF_TABLE_MODE": "auto", "PDF_CELL_VALIDATION": "on", "PDF_TABLE_HIERARCHY": "off"}), \
             patch.object(pipeline, "VLM", return_value=fake):
            pipeline.run(self.file, out, provider="gemini", model="offline-test")
        chunks = json.loads((out/"article_chunks.json").read_text())
        self.assertEqual(fake.calls, 2)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c["unit_type"] for c in chunks if c["start_page"] == 2],
                         ["table_row", "table_notes"])
        self.assertEqual(chunks[1]["table_id"], chunks[2]["table_id"])
        routing = json.loads((out/"page_routing.json").read_text())
        self.assertEqual([p["route"] for p in routing["pages"]], ["table_vlm", "table_vlm"])


    def test_mixed_one_row_notes_and_ordinary_body(self):
        from detect_structure import StructureBatch
        pdf = self.root / "mixed.pdf"
        make_pdf(pdf, ordinary_body=True)
        self.records[1].body_text = "Section X\nUnrelated body prose."
        responses = iter(self.records)
        class FakeVLM:
            provider = "gemini"
            model = "offline-test"
            def parse(self, *, system, content, schema, max_tokens):
                if schema is TablePage:
                    return next(responses)
                assert schema is StructureBatch
                return StructureBatch.model_validate({"warnings": [], "events": [{
                    "line_id": "p0002_l0001", "exact_text": "Section X",
                    "role": "primary_unit", "hierarchy_level": 1,
                    "unit_identifier": "X", "unit_kind": "section",
                    "visual_reason": "Printed heading"}]})
        out = self.root / "mixed_run"
        with patch.dict(os.environ, {"PDF_TABLE_MODE": "auto", "PDF_CELL_VALIDATION": "on", "PDF_TABLE_HIERARCHY": "off"}), \
             patch.object(pipeline, "VLM", return_value=FakeVLM()):
            pipeline.run(pdf, out, provider="gemini", model="offline-test")
        chunks = json.loads((out/"article_chunks.json").read_text())
        prose = [c for c in chunks if not c.get("table_id")]
        self.assertEqual(len(prose), 1)
        self.assertIn("Unrelated body prose.", prose[0]["text"])
        self.assertNotIn("Apply only", prose[0]["text"])
        self.assertEqual(sum("Unrelated body prose." in c["text"] for c in chunks), 1)
        self.assertEqual(sum("Apply only" in c["text"] for c in chunks), 1)

if __name__ == "__main__":
    unittest.main()
