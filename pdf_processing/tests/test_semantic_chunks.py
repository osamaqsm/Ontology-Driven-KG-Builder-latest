"""Offline tests for the final grouping/export; no changes to extraction."""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
from semantic_chunks import group_semantic_chunks
from table_processing import TablePage
from table_hierarchy import ScopePlan, resolve_plan
from test_table_hierarchy import raw, page, grid, body, plan, source, section, prepare


def with_scope(r, scope_plan, bodies=()):
    tables, rows, inventory, members = prepare(r, bodies)
    scopes, assigns, _ = resolve_plan(scope_plan, inventory, members)
    all_chunks = [*copy.deepcopy(bodies), *rows]
    for c in all_chunks:
        if c["chunk_id"] in assigns:
            c["source_context"] = assigns[c["chunk_id"]]
    all_chunks.sort(key=lambda c: (min(c["source_pages"]), bool(c.get("table_id"))))
    return all_chunks, tables


class SemanticChunkTests(unittest.TestCase):
    def test_same_section_across_pages_and_other_section_same_table(self):
        r=raw(page(1,grid(1,"Section 1",context=["Schedule 2"])),
              page(2,grid(1,continues=True,rows=[["Beta","14"]],headers=[])),
              page(3,grid(1,"Section 9")))
        p=plan(source("a0001","a0003",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2",
                      sections=[section("a0001","Section 1","1"),section("a0003","Section 9","9")]))
        detailed,tables=with_scope(r,p)
        original=copy.deepcopy(detailed)
        result,mapping,_=group_semantic_chunks(detailed,tables)
        self.assertEqual([c["id"] for c in result],["table_2_section_1","table_2_section_9"])
        self.assertEqual(len(mapping[0]["detailed_chunk_ids"]),2)
        self.assertEqual(mapping[0]["source_pages"],[1,2])
        self.assertIn("Alpha",result[0]["text"])
        self.assertIn("Beta",result[0]["text"])
        self.assertEqual(result[0]["text"].count("Schedule 2"),1)
        self.assertNotIn("table_0001",result[0]["text"])
        self.assertEqual(detailed,original)

    def test_unsectioned_schedule_is_one_chunk_and_note_preserved(self):
        r=raw(page(1,grid(1,"Schedule A")),
              page(2,grid(1,continues=True,rows=[["Beta","14"]],headers=[],notes="Qualifying note")))
        p=plan(source("a0001","a0003",heading="Schedule A",kind="schedule",identifier="A",
                      anchor="a0001",id_anchor="a0001",quote="Schedule A"))
        detailed,tables=with_scope(r,p)
        result,mapping,_=group_semantic_chunks(detailed,tables)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["id"],"table_A")
        self.assertEqual(len(mapping[0]["detailed_chunk_ids"]),3)
        self.assertIn("Qualifying note",result[0]["text"])
        self.assertNotIn("legal_section_identifier",result[0]["source_context"])

    def test_general_notes_and_associated_prose_not_assigned_to_section(self):
        r=raw(page(1,grid(1,"Section 1",context=["Schedule 2"],notes="General note")))
        b=body("qualifier",1,"Source-level qualification")
        p=plan(source("a0001","a0002",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2",
                      sections=[section("a0001","Section 1","1")],body=["qualifier"]))
        detailed,tables=with_scope(r,p,[b])
        result,mapping,_=group_semantic_chunks(detailed,tables)
        by_id={c["id"]:c for c in result}
        self.assertEqual(set(by_id),{"table_2_section_1","table_2_general"})
        general=by_id["table_2_general"]
        self.assertNotIn("legal_section_identifier",general["source_context"])
        self.assertIn("General note",general["text"])
        self.assertIn("Source-level qualification",general["text"])
        self.assertNotIn("General note",by_id["table_2_section_1"]["text"])

    def test_regular_article_text_retained_and_distinct_from_schedule_section(self):
        article=body("unit_0001",1,"Original article text")
        article.update(article_number=1,unit_label="Article 1")
        r=raw(page(2,grid(1,"Article 1",context=["Schedule 2"])))
        p=plan(source("a0001","a0001",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2",
                      sections=[section("a0001","Article 1","1")]))
        detailed,tables=with_scope(r,p,[article])
        result,_,_=group_semantic_chunks(detailed,tables)
        self.assertEqual([c["id"] for c in result],["article_1","table_2_section_1"])
        self.assertEqual(result[0]["text"],article["text"])
        self.assertNotIn("source_context",result[0])

    def test_unidentified_parent_does_not_invent_number(self):
        r=raw(page(1,grid(1,"Section 9",context=["Injury Schedule"])))
        p=plan(source("a0001","a0001",heading="Injury Schedule",kind="schedule",anchor="a0001",
                      sections=[section("a0001","Section 9","9")]))
        detailed,tables=with_scope(r,p)
        result,_,_=group_semantic_chunks(detailed,tables)
        self.assertEqual(result[0]["id"],"scope_0001_section_9")
        self.assertNotIn("legal_source_identifier",result[0]["source_context"])
        self.assertEqual(result[0]["source_context"]["legal_source_heading"],"Injury Schedule")

    def test_duplicate_printed_numbers_in_distinct_scopes_do_not_merge(self):
        r=raw(page(1,grid(1,"Schedule 2")),page(2,grid(1,"Other Schedule 2")))
        p=plan(source("a0001","a0001",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2"),
               source("a0002","a0002",heading="Other Schedule 2",kind="schedule",identifier="2",
                      anchor="a0002",id_anchor="a0002",quote="Other Schedule 2"))
        detailed,tables=with_scope(r,p)
        result,_,_=group_semantic_chunks(detailed,tables)
        self.assertEqual([c["id"] for c in result],["table_2_scope_0001","table_2_scope_0002"])
        self.assertEqual([c["source_context"]["source_scope_id"] for c in result],["scope_0001","scope_0002"])

    def test_spanning_context_preserved_once_and_multiline_cell_not_split(self):
        r=raw(page(1,grid(1,"Schedule 2",rows=[["Name","Value"],["Group heading",""],
                  ["Alpha\nwrapped description","12"],["Beta","14"]])),merged=[(1,1,2)])
        # grid start is followed by a spanning context row at first data row,
        # so both are in the same initial anchor.
        p=plan(source("a0001","a0001",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2"))
        detailed,tables=with_scope(r,p)
        result,mapping,_=group_semantic_chunks(detailed,tables)
        self.assertEqual(result[0]["text"].count("Group heading"),1)
        self.assertIn("Alpha\nwrapped description",result[0]["text"])
        self.assertEqual(len(mapping[0]["detailed_chunk_ids"]),3)

    def test_source_change_inside_grid_no_cross_scope_caption(self):
        r=raw(page(1,grid(1,"Schedule A",rows=[["Name","Value"],["Alpha","12"],
                     ["Schedule B",""],["Beta","14"]])),merged=[(1,1,3)])
        p=plan(source("a0001","a0001",heading="Schedule A",kind="schedule",identifier="A",
                      anchor="a0001",id_anchor="a0001",quote="Schedule A"),
               source("a0002","a0002",heading="Schedule B",kind="schedule",identifier="B",
                      anchor="a0002",id_anchor="a0002",quote="Schedule B"))
        detailed,tables=with_scope(r,p)
        result,_,warnings=group_semantic_chunks(detailed,tables)
        self.assertEqual([c["id"] for c in result],["table_A","table_B"])
        self.assertNotIn("Schedule A",result[1]["text"])
        self.assertIn("Beta",result[1]["text"])
        self.assertTrue(warnings)

    def test_invalid_wrapper_fails_not_silent_text_drop(self):
        r=raw(page(1,grid(1,"Schedule 2")))
        p=plan(source("a0001","a0001",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2"))
        detailed,tables=with_scope(r,p)
        detailed[0]["text"]="Unexpected format"
        with self.assertRaises(ValueError):
            group_semantic_chunks(detailed,tables)

    def test_end_to_end_same_scope_call_and_row_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pdf=root/"fixture.pdf"
            with pymupdf.open() as doc:
                for i in range(2):
                    p=doc.new_page()
                    p.insert_text((50,35),"Section 9")
                    for x in (50,150,250): p.draw_line((x,50),(x,110))
                    for y in (50,80,110): p.draw_line((50,y),(250,y))
                    for j, cells in enumerate([["Name","Value"],["Alpha","12"]]):
                        for k,val in enumerate(cells): p.insert_text((55+k*100,70+j*30),val)
                doc.save(pdf)
            records=[page(1,grid(1,"Section 9",context=["Schedule 2"])),page(2,grid(1,"Section 9"))]
            class Fake:
                provider="gemini"
                model="offline"
                calls=0
                scopes=0
                def parse(self,*,system,content,schema,max_tokens):
                    if schema is TablePage:
                        response=TablePage.model_validate(records[self.calls])
                        self.calls+=1
                        return response
                    assert schema is ScopePlan
                    self.scopes+=1
                    return plan(source("a0001","a0002",heading="Schedule 2",kind="schedule",identifier="2",
                      anchor="a0001",id_anchor="a0001",quote="Schedule 2",
                      sections=[section("a0001","Section 9","9")]))
            f=Fake()
            out=root/"out"
            with patch.dict(os.environ,{"PDF_TABLE_MODE":"auto","PDF_TABLE_HIERARCHY":"on",
                                        "PDF_TABLE_CHUNK_MODE":"semantic","PDF_CELL_VALIDATION":"off"}),                  patch.object(pipeline,"VLM",return_value=f):
                pipeline.run(pdf,out,provider="gemini",model="offline")
            self.assertEqual(f.calls,2);self.assertEqual(f.scopes,1)
            compact=json.loads((out/"article_chunks.json").read_text())
            raw_chunks=json.loads((out/"article_chunks_detailed.json").read_text())
            self.assertEqual(len(compact),1);self.assertEqual(len(raw_chunks),2)
            self.assertEqual(compact[0]["id"],"table_2_section_9")
            self.assertEqual(compact[0]["text"].count("Alpha"),2)
            with patch.dict(os.environ,{"PDF_TABLE_MODE":"auto","PDF_TABLE_HIERARCHY":"on",
                                        "PDF_TABLE_CHUNK_MODE":"row","PDF_CELL_VALIDATION":"off"}),                  patch.object(pipeline,"VLM",side_effect=AssertionError("Unexpected model call on cached table-only run")):
                pipeline.run(pdf,out,provider="gemini",model="offline",stage="chunk")
            self.assertEqual(json.loads((out/"article_chunks.json").read_text()),raw_chunks)
            self.assertEqual(json.loads((out/"semantic_chunk_map.json").read_text())["mode"],"row")


if __name__=="__main__":
    unittest.main()
