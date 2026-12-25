"""Tests for reviewed source IDs: no real model requests."""
from __future__ import annotations

import copy
import hashlib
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
from semantic_chunks import group_semantic_chunks
from source_identity import load_verified_source_metadata, apply_verified_identifiers
from table_processing import TablePage
from table_hierarchy import ScopePlan, resolve_plan
from test_table_hierarchy import raw, page, grid, plan, source, section, prepare


def reviewed(heading, identifier, quote=None):
    return {"heading": heading, "identifier": identifier,
            "evidence": {"file": "reviewed-original.pdf", "page": 17,
                         "quote": quote or f"Annex {identifier}"}}


def write_metadata(pdf, records, digest=None):
    pdf.with_suffix(".sources.json").write_text(json.dumps({
        "schema": "verified-table-identities-v1",
        "pdf_sha256": digest or hashlib.sha256(pdf.read_bytes()).hexdigest(),
        "sources": records}, ensure_ascii=False), encoding="utf-8")


def fixture():
    # Reverse legal numbering deliberately: no mapping by physical ordinal.
    r = raw(page(1, grid(1, "Section 1", context=["Injury annex"])),
            page(2, grid(1, "Section 1", context=["Disease annex"], notes="Note")))
    p = plan(source("a0001","a0001",heading="Injury annex",kind="schedule",anchor="a0001",
                    sections=[section("a0001","Section 1","1")]),
             source("a0002","a0003",heading="Disease annex",kind="schedule",anchor="a0002",
                    sections=[section("a0002","Section 1","1")]))
    tables, rows, inventory, members = prepare(r)
    scopes, assigns, warnings = resolve_plan(p, inventory, members)
    for row in rows:
        row["source_context"] = assigns[row["chunk_id"]]
    return scopes, rows, tables, warnings


class SourceIdentityTests(unittest.TestCase):
    def test_no_sidecar_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp)/"input.pdf"
            pdf.write_bytes(b"pdf")
            self.assertEqual(load_verified_source_metadata(pdf), [])
        scopes, rows, _, warnings = fixture()
        before = copy.deepcopy((scopes, rows, warnings))
        ret = apply_verified_identifiers(scopes, rows, warnings, [])
        self.assertEqual((scopes, rows, ret), before)

    def test_valid_metadata_reversed_order_and_notes(self):
        scopes, rows, tables, warnings = fixture()
        before, old_map, _ = group_semantic_chunks(rows,tables)
        texts = [r["text"] for r in rows]
        updated = apply_verified_identifiers(scopes, rows, warnings,
                            [reviewed("Disease annex","8"), reviewed("Injury annex","42")])
        after, new_map, _ = group_semantic_chunks(rows,tables)
        self.assertEqual([c["id"] for c in after],["table_42_section_1","table_8_section_1","table_8_general"])
        self.assertEqual([c["text"] for c in before],[c["text"] for c in after])
        self.assertEqual([x["detailed_chunk_ids"] for x in old_map],[x["detailed_chunk_ids"] for x in new_map])
        self.assertEqual(texts,[r["text"] for r in rows])
        self.assertEqual([c["source_context"]["legal_source_identifier"] for c in after],["42","8","8"])
        self.assertTrue(all(c["source_context"]["identity_origin"]=="verified_source_metadata" for c in after))
        self.assertTrue(all(s["evidence"]["reviewed_identifier_evidence"]["page"]==17 for s in scopes))
        self.assertEqual(len(updated),1)
        self.assertEqual(updated[0]["type"],"reviewed_source_identifiers_applied")
        self.assertNotIn("legal_section_identifier",after[-1]["source_context"])

    def test_partial_metadata_does_not_guess_unresolved(self):
        scopes, rows, tables, warnings = fixture()
        updated = apply_verified_identifiers(scopes,rows,warnings,[reviewed("Injury annex","42")])
        result,_,_=group_semantic_chunks(rows,tables)
        self.assertEqual(result[0]["id"],"table_42_section_1")
        self.assertEqual(result[1]["id"],"scope_0002_section_1")
        self.assertNotIn("legal_source_identifier",result[1]["source_context"])
        self.assertEqual(sum(w.get("source_scope_id")=="scope_0002" for w in updated),1)

    def test_unmatched_heading_and_duplicate_scope_fail_before_mutation(self):
        scopes, rows, _, warnings = fixture()
        before=copy.deepcopy((scopes,rows,warnings))
        with self.assertRaisesRegex(ValueError,"exactly one"):
            apply_verified_identifiers(scopes,rows,warnings,
                 [reviewed("Injury annex","2"),reviewed("Unknown annex","1")])
        self.assertEqual((scopes,rows,warnings),before)
        scopes[1]["legal_source_heading"]=scopes[0]["legal_source_heading"]
        with self.assertRaisesRegex(ValueError,"found 2"):
            apply_verified_identifiers(scopes,rows,warnings,[reviewed("Injury annex","2")])

    def test_conflicting_printed_id_rejected(self):
        scopes,rows,_,warnings=fixture()
        scopes[0]["legal_source_identifier"]="13"
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            apply_verified_identifiers(scopes,rows,warnings,[reviewed("Injury annex","2")])
        self.assertEqual(scopes[0]["legal_source_identifier"],"13")

    def test_count_and_context_consistency(self):
        scopes,rows,_,warnings=fixture()
        with self.assertRaisesRegex(ValueError,"member count mismatch"):
            apply_verified_identifiers(scopes,rows[1:],warnings,[reviewed("Injury annex","2")])
        rows[0]["source_context"]["legal_source_heading"]="Wrong"
        with self.assertRaisesRegex(ValueError,"Inconsistent"):
            apply_verified_identifiers(scopes,rows,warnings,[reviewed("Injury annex","2")])

    def test_pdf_hash_evidence_and_unicode(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf=Path(tmp)/"other.pdf";pdf.write_bytes(b"some pdf")
            record=reviewed("An original annex","2","الجدول رقم ٢")
            write_metadata(pdf,[record])
            self.assertEqual(load_verified_source_metadata(pdf),[record])
            write_metadata(pdf,[record],"wrong")
            with self.assertRaisesRegex(ValueError,"different PDF"):
                load_verified_source_metadata(pdf)
            write_metadata(pdf,[reviewed("Annex","2","Annex 12")])
            with self.assertRaisesRegex(ValueError,"does not contain"):
                load_verified_source_metadata(pdf)
            write_metadata(pdf,[record,record])
            with self.assertRaisesRegex(ValueError,"repeated"):
                load_verified_source_metadata(pdf)

    def test_explicit_arabic_digits_aliases_are_readable(self):
        r=raw(page(1,grid(1,"Section ٣",context=["Annex ٢"])))
        p=plan(source("a0001","a0001",heading="Annex ٢",kind="schedule",identifier="٢",
                      anchor="a0001",id_anchor="a0001",quote="Annex ٢",
                      sections=[section("a0001","Section ٣","٣")]))
        tables,rows,inventory,members=prepare(r)
        _,assigns,_=resolve_plan(p,inventory,members)
        for row in rows:row["source_context"]=assigns[row["chunk_id"]]
        after,_,_=group_semantic_chunks(rows,tables)
        self.assertEqual(after[0]["id"],"table_2_section_3")
        self.assertEqual(after[0]["source_context"]["legal_source_identifier"],"٢")
        self.assertEqual(after[0]["source_context"]["legal_section_identifier"],"٣")

    def test_cached_pipeline_metadata_then_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pdf=root/"fixture.pdf";out=root/"out"
            with pymupdf.open() as doc:
                for i in range(2):
                    p=doc.new_page()
                    p.insert_text((50,35),"Section 1")
                    for x in (50,150,250):p.draw_line((x,50),(x,110))
                    for y in (50,80,110):p.draw_line((50,y),(250,y))
                    for j, cells in enumerate([["Name","Value"],["Alpha","12"]]):
                        for k,val in enumerate(cells):p.insert_text((55+k*100,70+j*30),val)
                doc.save(pdf)
            records=[page(1,grid(1,"Section 1",context=["Injury annex"])),
                     page(2,grid(1,"Section 1",context=["Injury annex"]))]
            class Fake:
                provider="gemini";model="offline";calls=0;scopes=0
                def parse(self,*,system,content,schema,max_tokens):
                    if schema is TablePage:
                        result=TablePage.model_validate(records[self.calls]);self.calls+=1
                        return result
                    assert schema is ScopePlan
                    self.scopes+=1
                    return plan(source("a0001","a0002",heading="Injury annex",kind="schedule",anchor="a0001",
                                  sections=[section("a0001","Section 1","1")]))
            f=Fake()
            settings={"PDF_TABLE_MODE":"auto","PDF_TABLE_HIERARCHY":"on",
                      "PDF_TABLE_CHUNK_MODE":"semantic","PDF_CELL_VALIDATION":"off",
                      "PDF_REVIEWED_SOURCE_METADATA":"on"}
            with patch.dict(os.environ,settings),patch.object(pipeline,"VLM",return_value=f):
                pipeline.run(pdf,out,provider="gemini",model="offline")
            self.assertEqual((f.calls,f.scopes),(2,1))
            before=json.loads((out/"article_chunks.json").read_text())
            cache_files=["manifest.json","table_extraction.json","table_scope_detection.json"]
            cache={name:(out/name).read_bytes() for name in cache_files}
            self.assertEqual(before[0]["id"],"scope_0001_section_1")
            write_metadata(pdf,[reviewed("Injury annex","42")])
            with patch.dict(os.environ,settings),patch.object(pipeline,"VLM",side_effect=AssertionError("unexpected API call")):
                pipeline.run(pdf,out,provider="gemini",model="offline",stage="chunk")
                after=json.loads((out/"article_chunks.json").read_text())
                self.assertEqual(after[0]["id"],"table_42_section_1")
                self.assertEqual(after[0]["text"],before[0]["text"])
                self.assertEqual(json.loads((out/"table_scopes.json").read_text())["scopes"][0]["legal_source_identifier"],"42")
                self.assertEqual(cache,{name:(out/name).read_bytes() for name in cache_files})
                pdf.with_suffix(".sources.json").unlink()
                pipeline.run(pdf,out,provider="gemini",model="offline",stage="chunk")
                self.assertEqual(json.loads((out/"article_chunks.json").read_text()),before)


if __name__=="__main__":
    unittest.main()
