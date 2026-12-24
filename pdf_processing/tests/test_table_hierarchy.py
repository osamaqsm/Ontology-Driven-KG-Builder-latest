"""Global source boundary regression: offline model observations, real assembly."""
from __future__ import annotations

import copy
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
from table_processing import TablePage, assemble_tables, table_chunks
from table_hierarchy import ScopePlan, build_inventory, resolve_plan, detect_scopes


def grid(index, title=None, *, context=(), continues=False, rows=None, headers=None, notes=""):
    rows = rows or [["Name", "Value"], ["Alpha", "12"]]
    return dict(table_index=index, title=title, table_identifier=None,
                context_lines=list(context), continues_previous=continues,
                header_rows=[1] if headers is None else headers, notes_text=notes, warnings=[],
                rows=[dict(row_index=i, row_identifier=None, cells=c) for i, c in enumerate(rows,1)])


def page(number, *tables, body=""):
    return dict(page_number=number, tables=list(tables), body_text=body,
                page_furniture=[], uncertain_fragments=[])


def geometry(record, merged=()):
    grids = []
    for t in record["tables"]:
        y=50+(t["table_index"]-1)*200
        boxes = []
        for i in range(len(t["rows"])):
            y0=y+i*30
            if (record["page_number"], t["table_index"], i+1) in merged:
                boxes.append([[50,y0,250,y0+30],None])
            else:
                boxes.append([[50,y0,150,y0+30],[150,y0,250,y0+30]])
        grids.append(dict(table_index=t["table_index"],bbox=[50,y,250,y+30*len(boxes)],
                          row_count=len(boxes),col_count=2,cell_bboxes=boxes))
    return dict(page_number=record["page_number"],page_bbox=[0,0,595,842],grids=grids)


def raw(*pages, merged=()):
    return dict(schema="geometry-table-extraction-v1",
                state=dict(layout=[geometry(p, merged) for p in pages]),
                pages=list(pages))


def source(first, last, *, heading=None, kind=None, identifier=None, anchor=None,
           id_anchor=None, quote=None, sections=(), body=()):
    return dict(first_anchor_id=first,last_anchor_id=last,source_heading=heading,
                heading_anchor_id=anchor,source_kind=kind,source_identifier=identifier,
                identifier_anchor_id=id_anchor,identifier_evidence_text=quote,
                sections=list(sections),body_chunk_ids=list(body))


def section(anchor, heading, identifier):
    return dict(start_anchor_id=anchor,section_heading=heading,section_identifier=identifier)


def prepare(r, body=(), structure=None):
    tables,_=assemble_tables(r)
    rows=table_chunks(tables)
    inventory,members=build_inventory(r,tables,rows,list(body),structure or {})
    return tables,rows,inventory,members


def plan(*ranges):
    return ScopePlan.model_validate({"scopes":list(ranges)})


def body(chunk_id, page, text):
    return dict(chunk_id=chunk_id,source_pages=[page],unit_label=text,
                unit_type="prose",container_path=[],text=text)


class GlobalScopeTests(unittest.TestCase):
    def test_one_source_four_grids_then_new_independent_source(self):
        # Deliberately skip internal section numbers like the actual excerpt.
        r=raw(page(1,grid(1,"Section 1",context=["Schedule 2"])),
              page(2,grid(1,"Section 9"),grid(2,"Section 10"),grid(3,"Section 11")),
              page(3,grid(1,continues=True,rows=[["Beta","14"]],headers=[])),
              page(4,grid(1,"Annex B")))
        _,rows,inv,members=prepare(r)
        sections=[section("a0001","Section 1","1"),section("a0002","Section 9","9"),
                  section("a0003","Section 10","10"),section("a0004","Section 11","11")]
        scopes,assigned,_=resolve_plan(plan(
            source("a0001","a0005",heading="Schedule 2",kind="schedule",identifier="2",
                   anchor="a0001",id_anchor="a0001",quote="Schedule 2",sections=sections),
            source("a0006","a0006",heading="Annex B",kind="annex",identifier="B",
                   anchor="a0006",id_anchor="a0006",quote="Annex B")),inv,members)
        self.assertEqual(len(scopes),2)
        self.assertEqual(len(scopes[0]["physical_table_ids"]),4)
        self.assertTrue(all(assigned[c["chunk_id"]]["legal_source_identifier"]=="2" for c in rows[:-1]))
        self.assertEqual(assigned[rows[-2]["chunk_id"]]["legal_section_identifier"],"11")
        self.assertEqual(assigned[rows[-1]["chunk_id"]]["legal_source_identifier"],"B")

    def test_parent_missing_group_without_invented_number(self):
        r=raw(page(1,grid(1,"Section 9"),grid(2,"Section 10")),page(3,grid(1,"Section 11")))
        _,rows,inv,members=prepare(r)
        scopes,assign,_=resolve_plan(plan(source("a0001","a0003",sections=[
            section("a0001","Section 9","9"),section("a0002","Section 10","10"),
            section("a0003","Section 11","11")])),inv,members)
        self.assertEqual(len(scopes),1)
        self.assertEqual(scopes[0]["source_identity_status"],"unresolved")
        self.assertTrue(all("legal_source_identifier" not in assign[c["chunk_id"]] for c in rows))

    def test_later_continuation_evidence_can_identify_parent(self):
        r=raw(page(1,grid(1,"Industrial injuries",context=["Industrial injuries schedule"])),
              page(2,grid(1,"Section 9",context=["Continued Schedule 2"])))
        _,_,inv,members=prepare(r)
        scopes,_,_=resolve_plan(plan(source("a0001","a0002",heading="Industrial injuries schedule",
             kind="schedule",identifier="2",anchor="a0001",id_anchor="a0002",
             quote="Continued Schedule 2")),inv,members)
        self.assertEqual(scopes[0]["legal_source_identifier"],"2")

    def test_unanchored_identity_rejected_and_number_not_from_other_group(self):
        r=raw(page(1,grid(1,"Scope A")),page(2,grid(1,"Schedule 2")))
        _,_,inv,members=prepare(r)
        scopes,_,warn=resolve_plan(plan(
            source("a0001","a0001",heading="Scope A",kind="schedule",identifier="2",
                anchor="a0001",id_anchor="a0002",quote="Schedule 2"),
            source("a0002","a0002",heading="Invented source",anchor="a0002",kind="table")),inv,members)
        self.assertNotIn("legal_source_identifier",scopes[0])
        self.assertEqual(scopes[0]["source_identity_status"],"heading_only")
        self.assertNotIn("legal_source_heading",scopes[1])
        self.assertTrue(warn)

    def test_section_cannot_be_parent(self):
        r=raw(page(1,grid(1,"Section 9")))
        _,_,inv,members=prepare(r)
        scopes,_,_=resolve_plan(plan(source("a0001","a0001",heading="Section 9",kind="table",
                  identifier="9",anchor="a0001",id_anchor="a0001",quote="Section 9",
                  sections=[section("a0001","Section 9","9")])),inv,members)
        self.assertNotIn("legal_source_identifier",scopes[0])
        self.assertNotIn("legal_source_heading",scopes[0])

    def test_change_parent_inside_grid_and_attach_notes(self):
        r=raw(page(1,grid(1,"Schedule A",rows=[["Name","Value"],["Alpha","12"],
               ["Schedule B",""],["Beta","14"]],notes="Scope B qualification")),
              merged=[(1,1,3)])
        tables,rows,inv,members=prepare(r)
        self.assertEqual(len(tables),1)
        self.assertEqual([x["kind"] for x in inv["table_anchors"]],
                         ["grid_start","spanning_context","table_notes"])
        scopes,assign,_=resolve_plan(plan(
            source("a0001","a0001",heading="Schedule A",kind="schedule",identifier="A",
                        anchor="a0001",id_anchor="a0001",quote="Schedule A"),
            source("a0002","a0003",heading="Schedule B",kind="schedule",identifier="B",
                        anchor="a0002",id_anchor="a0002",quote="Schedule B")),inv,members)
        self.assertEqual([assign[c["chunk_id"]]["legal_source_identifier"] for c in rows],["A","B","B","B"])
        self.assertEqual(len(scopes),2)

    def test_body_only_if_explicit_and_local(self):
        b=[body("main",1,"Main provision references Schedule 2"),
           body("related",3,"Qualification belonging to Schedule 2"),
           body("later",8,"Unrelated body")]
        r=raw(page(2,grid(1,"Schedule 2")),page(3,grid(1,"Section 2")))
        _,_,inv,members=prepare(r,b)
        scopes,assign,warn=resolve_plan(plan(source("a0001","a0002",heading="Schedule 2",
            kind="schedule",identifier="2",anchor="a0001",id_anchor="a0001",quote="Schedule 2",
            body=["related","later"])),inv,members)
        self.assertIn("related",assign)
        self.assertNotIn("main",assign)
        self.assertNotIn("later",assign)
        self.assertEqual(scopes[0]["body_chunk_ids"],["related"])
        self.assertTrue(warn)

    def test_parent_heading_on_body_only_page(self):
        r=raw(page(2,grid(1,"Section 1")))
        _,_,inv,members=prepare(r,structure={"candidate_instances":[
            {"role":"container_title","line_id":"p0001_l0004","exact_text":"Schedule 7"}]})
        scopes,_,_=resolve_plan(plan(source("a0001","a0001",heading="Schedule 7",
             kind="schedule",identifier="7",anchor="h_p0001_l0004",id_anchor="h_p0001_l0004",
             quote="Schedule 7")),inv,members)
        self.assertEqual(scopes[0]["legal_source_identifier"],"7")

    def test_missing_duplicate_and_reversed_anchors_fail(self):
        r=raw(page(1,grid(1,"One"),grid(2,"Two")))
        _,_,inv,members=prepare(r)
        for p in [plan(source("a0002","a0002")),plan(source("a0001","a0001")),
                  plan(source("a0001","a0002"),source("a0002","a0002")),
                  plan(source("a0001","a9999")),plan(source("a0002","a0001"))]:
            with self.assertRaises(ValueError):
                resolve_plan(p,inv,members)

    def test_scope_cache_reuse_and_no_row_mutation(self):
        r=raw(page(1,grid(1,"Schedule 2")),page(2,grid(1,"Section 9")))
        tables,rows,inv,members=prepare(r)
        original=copy.deepcopy(rows)
        class Fake:
            calls=0
            def parse(self, **kwargs):
                self.calls+=1
                self.assertion=kwargs["schema"] is ScopePlan
                return plan(source("a0001","a0002",heading="Schedule 2",
                    kind="schedule",identifier="2",anchor="a0001",id_anchor="a0001",quote="Schedule 2"))
        f=Fake()
        with tempfile.TemporaryDirectory() as temp:
            for _ in range(2):
                detect_scopes(Path(temp),r,tables,rows,[],{},get_vlm=lambda:f,
                              provider="gemini",model="offline",refresh=False)
            self.assertEqual(f.calls,1)
            self.assertTrue(f.assertion)
        for c in rows:
            self.assertEqual(c["source_context"]["source_scope_id"],"scope_0001")
            c.pop("source_context")
        self.assertEqual(rows,original)

    def test_three_sources_in_document_order_not_numeric_order(self):
        r=raw(page(1,grid(1,"Schedule 2"),grid(2,"Section 1")),
              page(2,grid(1,"Schedule 3")),page(3,grid(1,"Schedule 1")))
        _,rows,inv,members=prepare(r)
        scopes,assign,_=resolve_plan(plan(
            source("a0001","a0002",heading="Schedule 2",kind="schedule",
                   identifier="2",anchor="a0001",id_anchor="a0001",quote="Schedule 2"),
            source("a0003","a0003",heading="Schedule 3",kind="schedule",
                   identifier="3",anchor="a0003",id_anchor="a0003",quote="Schedule 3"),
            source("a0004","a0004",heading="Schedule 1",kind="schedule",
                   identifier="1",anchor="a0004",id_anchor="a0004",quote="Schedule 1")),inv,members)
        self.assertEqual([s["legal_source_identifier"] for s in scopes],["2","3","1"])
        self.assertEqual([assign[c["chunk_id"]]["source_scope_id"] for c in rows],
                         ["scope_0001","scope_0001","scope_0002","scope_0003"])

    def test_notes_cannot_be_independent_scope_or_open_section(self):
        r=raw(page(1,grid(1,"Schedule 2",notes="Qualification")))
        _,_,inv,members=prepare(r)
        with self.assertRaises(ValueError):
            resolve_plan(plan(source("a0001","a0001"),source("a0002","a0002")),inv,members)

    def test_invalid_plan_is_not_cached_as_success(self):
        r=raw(page(1,grid(1,"Schedule 2")),page(2,grid(1,"Section 9")))
        tables,rows,_,_=prepare(r)
        class Fake:
            def parse(self, **kwargs):
                return plan(source("a0001","a0001"))
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            with self.assertRaises(ValueError):
                detect_scopes(out,r,tables,rows,[],{},get_vlm=Fake,
                              provider="gemini",model="offline",refresh=False)
            self.assertTrue((out/"table_scope_detection_invalid.json").exists())
            self.assertFalse((out/"table_scope_detection.json").exists())

    def test_pipeline_global_call_once_vs_off(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            pdf=root/"fixture.pdf"
            with pymupdf.open() as doc:
                for i in range(2):
                    p=doc.new_page()
                    p.insert_text((50,35),"Schedule 2" if i==0 else "Section 9")
                    for x in (50,150,250): p.draw_line((x,50),(x,110))
                    for y in (50,80,110): p.draw_line((50,y),(250,y))
                    for j,cells in enumerate([["Name","Value"],["Alpha","12"]]):
                        for k,val in enumerate(cells):
                            p.insert_text((55+k*100,70+j*30),val)
                doc.save(pdf)
            records=[page(1,grid(1,"Schedule 2")),page(2,grid(1,"Section 9"))]
            outputs={}
            for enabled in ("on","off"):
                class Fake:
                    provider="gemini"
                    model="offline"
                    calls=0
                    scope_calls=0
                    def parse(self, *, system, content, schema, max_tokens):
                        if schema is TablePage:
                            response=TablePage.model_validate(records[self.calls])
                            self.calls+=1
                            return response
                        assert schema is ScopePlan
                        self.scope_calls+=1
                        return plan(source("a0001","a0002",heading="Schedule 2",kind="schedule",
                            identifier="2",anchor="a0001",id_anchor="a0001",quote="Schedule 2",
                            sections=[section("a0002","Section 9","9")]))
                fake=Fake()
                out=root/enabled
                with patch.dict(os.environ,{"PDF_TABLE_MODE":"auto","PDF_TABLE_HIERARCHY":enabled,
                                            "PDF_CELL_VALIDATION":"off","PDF_TABLE_CHUNK_MODE":"row"}),patch.object(pipeline,"VLM",return_value=fake):
                    pipeline.run(pdf,out,provider="gemini",model="offline")
                self.assertEqual(fake.calls,2)
                self.assertEqual(fake.scope_calls,1 if enabled=="on" else 0)
                outputs[enabled]=json.loads((out/"article_chunks.json").read_text())
            self.assertTrue(all(c["source_context"]["legal_source_identifier"]=="2" for c in outputs["on"]))
            for c in outputs["on"]: c.pop("source_context")
            self.assertEqual(outputs["on"],outputs["off"])


if __name__=="__main__":
    unittest.main()
