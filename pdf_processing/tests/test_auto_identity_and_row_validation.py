"""Offline regression for automatic source evidence and optional row identifiers."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
from table_processing import TablePage, detect_layout, validate_page, validate_records
from table_hierarchy import (ScopePlan, build_inventory, native_caption_candidates,
                             resolve_plan, _complete_identifier_evidence)
from test_table_hierarchy import raw, page, grid, plan, source, section, prepare


def draw_table(p, caption, top=70):
    p.insert_text((55, top-18), caption)
    for x in (50,150,250):
        p.draw_line((x,top),(x,top+60))
    for y in (top,top+30,top+60):
        p.draw_line((50,y),(250,y))
    for j,cells in enumerate([["Name","Value"],["Alpha","12"]]):
        for k,val in enumerate(cells):
            p.insert_text((55+k*100,top+20+j*30),val)


class RowIdentifierRecovery(unittest.TestCase):
    def fixture(self):
        r=raw(page(1,grid(1,"Annex 8",rows=[["Code","Value"],["4. A","Value"]])))
        record=r["pages"][0]
        record["tables"][0]["rows"][1]["row_identifier"]="4"
        return TablePage.model_validate(record),r["state"]["layout"][0]

    def test_optional_identifier_discarded_without_cell_changes(self):
        response,entry=self.fixture()
        original=copy.deepcopy(response.model_dump())
        with self.assertRaisesRegex(ValueError,"identifier is not a complete source cell"):
            validate_page(response,entry)
        validate_page(response,entry,discard_invalid_row_identifiers=True)
        after=response.model_dump()
        expected=copy.deepcopy(original)
        expected["tables"][0]["rows"][1]["row_identifier"]=None
        expected["tables"][0]["warnings"]=after["tables"][0]["warnings"]
        self.assertEqual(after,expected)
        self.assertIn("row 2",after["tables"][0]["warnings"][0])
        self.assertIn("All cell text preserved",after["tables"][0]["warnings"][0])
        validate_page(response,entry)  # sanitized cache is strictly valid

    def test_valid_identifier_and_null_unchanged(self):
        response,entry=self.fixture()
        response.tables[0].rows[1].row_identifier="4. A"
        before=response.model_dump()
        validate_page(response,entry,discard_invalid_row_identifiers=True)
        self.assertEqual(response.model_dump(),before)
        response.tables[0].rows[1].row_identifier=None
        before=response.model_dump()
        validate_page(response,entry,discard_invalid_row_identifiers=True)
        self.assertEqual(response.model_dump(),before)

    def test_structural_errors_still_fail_without_metadata_mutation(self):
        response,entry=self.fixture()
        response.tables[0].rows[0].cells.pop()
        before=response.model_dump()
        with self.assertRaisesRegex(ValueError,"expected 2 cells"):
            validate_page(response,entry,discard_invalid_row_identifiers=True)
        self.assertEqual(before,response.model_dump())
        response,entry=self.fixture()
        response.tables[0].rows.pop()
        with self.assertRaisesRegex(ValueError,"expected rows"):
            validate_page(response,entry,discard_invalid_row_identifiers=True)
        response,entry=self.fixture()
        entry["grids"][0]["cell_bboxes"][1][1]=None
        before=response.model_dump()
        with self.assertRaisesRegex(ValueError,"merged/unavailable"):
            validate_page(response,entry,discard_invalid_row_identifiers=True)
        self.assertEqual(before,response.model_dump())

    def test_cached_records_remain_strict(self):
        result,entry=self.fixture()
        cached={"schema":"geometry-table-extraction-v1",
                "state":{"layout":[entry]},"pages":[result.model_dump()]}
        with self.assertRaisesRegex(ValueError,"identifier is not a complete source cell"):
            validate_records(cached)


class AutomaticSourceEvidence(unittest.TestCase):
    def test_full_caption_not_bare_number_or_fragment(self):
        self.assertTrue(_complete_identifier_evidence("2","Schedule 2",["Schedule 2"]))
        self.assertFalse(_complete_identifier_evidence("2","2",["2","Schedule 2"]))
        self.assertFalse(_complete_identifier_evidence("2","Law 2",["Injury schedule attached to Law 2"]))
        self.assertFalse(_complete_identifier_evidence("2","Schedule 12",["Schedule 12"]))
        self.assertTrue(_complete_identifier_evidence("2","جدول رقم٢",["جدول رقم٢"]))

    def test_ambiguous_title_does_not_use_number_by_order(self):
        r=raw(page(1,grid(1,"Section 1",context=["Injury schedule attached to Law 2"])))
        _,rows,inv,members=prepare(r)
        # Missing reliable parent identity: retain the title, never guess.
        s,_,_=resolve_plan(plan(source("a0001","a0001",heading="Injury schedule attached to Law 2",
            kind="schedule",anchor="a0001",sections=[section("a0001","Section 1","1")])),inv,members)
        self.assertEqual(s[0]["source_identity_status"],"heading_only")
        # Even a spurious model proposal quoting only a law fragment is rejected.
        s,_,_=resolve_plan(plan(source("a0001","a0001",heading="Injury schedule attached to Law 2",
            kind="schedule",anchor="a0001",identifier="2",id_anchor="a0001",quote="Law 2")),inv,members)
        self.assertNotIn("legal_source_identifier",s[0])
        self.assertIsNone(s[0]["evidence"]["identifier_evidence_text"])

    def test_native_caption_can_ground_id_omitted_from_visual_title(self):
        r=raw(page(1,grid(1,"Section 3",context=["Injury schedule"])))
        tables,rows,_,_=prepare(r)
        f=tables[0]["fragments"][0]
        inv,members=build_inventory(r,tables,rows,[],{},
                     native_captions={(1,tuple(f["bbox"])):["Schedule 42 — Injury schedule"]})
        self.assertNotIn("Schedule 42 — Injury schedule",inv["table_anchors"][0]["visible_text"])
        s,assign,_=resolve_plan(plan(source("a0001","a0001",heading="Injury schedule",
            kind="schedule",anchor="a0001",identifier="42",id_anchor="a0001",
            quote="Schedule 42 — Injury schedule",sections=[section("a0001","Section 3","3")])),inv,members)
        self.assertEqual(s[0]["legal_source_identifier"],"42")
        self.assertEqual(assign[rows[0]["chunk_id"]]["legal_section_identifier"],"3")

    def test_notes_cannot_supply_parent_identity(self):
        r=raw(page(1,grid(1,"Injury schedule",notes="See Schedule 7")))
        _,_,inv,members=prepare(r)
        s,_,_=resolve_plan(plan(source("a0001","a0002",heading="Injury schedule",
            kind="schedule",anchor="a0001",identifier="7",id_anchor="a0002",
            quote="See Schedule 7")),inv,members)
        self.assertNotIn("legal_source_identifier",s[0])

    def test_native_geometry_evidence_is_local_and_excludes_data(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf=Path(folder)/"captions.pdf"
            with pymupdf.open() as d:
                p=d.new_page()
                draw_table(p,"Schedule 42",top=70)
                draw_table(p,"Schedule 8",top=220)
                d.save(pdf)
            layout=detect_layout(pdf)
            self.assertEqual(len(layout[0]["grids"]),2)
            native=native_caption_candidates(pdf,layout)
            first=native[(1,tuple(layout[0]["grids"][0]["bbox"]))]
            second=native[(1,tuple(layout[0]["grids"][1]["bbox"]))]
            self.assertIn("Schedule 42",first)
            self.assertIn("Schedule 8",second)
            self.assertNotIn("Schedule 42",second)
            self.assertFalse(any("Alpha" in t or "Value" in t for t in [*first,*second]))

    def test_fullwidth_native_evidence_attached_to_correct_anchor(self):
        # A continuation caption may be discovered within a full-width row,
        # even if the corresponding VLM text does not include its number.
        r=raw(page(1,grid(1,"Injury schedule",rows=[["Name","Value"],["Alpha","12"],
             ["Continued",""],["Beta","14"]])),merged=[(1,1,3)])
        tables,rows,_,_=prepare(r)
        spanning=next(row for row in tables[0]["rows"] if row["row_kind"]=="spanning_context")
        box=next(box for box in spanning["cell_bboxes"] if box)
        inv,members=build_inventory(r,tables,rows,[],{},
                                     native_captions={(1,tuple(box)):["Continued Schedule 24"]})
        self.assertEqual(inv["table_anchors"][1]["native_caption_candidates"],["Continued Schedule 24"])
        s,assign,_=resolve_plan(plan(source("a0001","a0002",heading="Injury schedule",kind="schedule",
            anchor="a0001",identifier="24",id_anchor="a0002",quote="Continued Schedule 24")),inv,members)
        self.assertEqual(s[0]["legal_source_identifier"],"24")
        self.assertTrue(all(x["legal_source_identifier"]=="24" for x in assign.values()))

    def test_combined_pipeline_automatic_with_untrusted_old_sidecar_and_invalid_row_id(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);pdf=root/"test.pdf";out=root/"out"
            with pymupdf.open() as d:
                for caption in ["Schedule 42","Schedule 8"]:
                    p=d.new_page();draw_table(p,caption)
                d.save(pdf)
            # An accidental leftover sidecar must not become default input.
            pdf.with_suffix(".sources.json").write_text("not even a valid JSON",encoding="utf-8")
            observations=[page(1,grid(1,"Injury schedule")),page(2,grid(1,"Other schedule"))]
            observations[0]["tables"][0]["rows"][1]["row_identifier"]="1"
            class Fake:
                calls=0
                scopes=0
                def parse(self,*,system,content,schema,max_tokens):
                    if schema is TablePage:
                        result=TablePage.model_validate(observations[self.calls]);self.calls+=1
                        return result
                    assert schema is ScopePlan
                    self.scopes+=1
                    anchors=json.loads(content[0]["text"])["table_anchors"]
                    assert "Schedule 42" in anchors[0]["native_caption_candidates"]
                    assert "Schedule 8" in anchors[1]["native_caption_candidates"]
                    return plan(
                        source("a0001","a0001",heading="Injury schedule",kind="schedule",
                               identifier="42",anchor="a0001",id_anchor="a0001",quote="Schedule 42"),
                        source("a0002","a0002",heading="Other schedule",kind="schedule",
                               identifier="8",anchor="a0002",id_anchor="a0002",quote="Schedule 8"))
            f=Fake()
            settings={"PDF_TABLE_MODE":"auto","PDF_TABLE_HIERARCHY":"on","PDF_TABLE_CHUNK_MODE":"semantic",
                      "PDF_CELL_VALIDATION":"off","PDF_REVIEWED_SOURCE_METADATA":"off"}
            with patch.dict(os.environ,settings),patch.object(pipeline,"VLM",return_value=f):
                pipeline.run(pdf,out,provider="gemini",model="offline")
            self.assertEqual((f.calls,f.scopes),(2,1))
            final=json.loads((out/"article_chunks.json").read_text())
            self.assertEqual([c["id"] for c in final],["table_42","table_8"])
            self.assertIn("Alpha",final[0]["text"])
            self.assertIn("12",final[0]["text"])
            record=json.loads((out/"table_extraction.json").read_text())["pages"][0]["tables"][0]
            self.assertEqual(record["rows"][1]["cells"],["Alpha","12"])
            self.assertIsNone(record["rows"][1]["row_identifier"])
            self.assertTrue(any("row_identifier discarded" in w.get("message","")
                                for w in json.loads((out/"chunking_audit.json").read_text())["warnings"]))
            self.assertNotIn("metadata_source",json.loads((out/"table_scopes.json").read_text()))
            with patch.dict(os.environ,settings),patch.object(pipeline,"VLM",side_effect=AssertionError("unexpected call")):
                pipeline.run(pdf,out,provider="gemini",model="offline",stage="chunk")
            self.assertEqual(json.loads((out/"article_chunks.json").read_text()),final)


if __name__=="__main__":
    unittest.main()
