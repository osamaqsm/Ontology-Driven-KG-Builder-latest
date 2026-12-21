"""Offline generic regression coverage for compact table chunks."""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from table_processing import assemble_tables, table_chunks


def grid_fixture():
    # Three physical columns; the names here are test data, not production rules.
    # Header row 1 is a full-width caption; header 2 has a two-column group.
    def box(row, c1, c2):
        return [100*c1, 20*(row-1), 100*c2, 20*row]
    rects = [
        [box(1,0,3), None, None],
        [box(2,0,2), None, box(2,2,3)],
        [box(3,0,1), box(3,1,2), box(3,2,3)],
        [box(4,0,3), None, None],
        [box(5,0,1), box(5,1,2), box(5,2,3)],
        [box(6,0,2), None, box(6,2,3)],
        [box(7,0,1), box(7,1,2), box(7,2,3)],
        [box(8,0,3), None, None],
    ]
    values = [
        ["Main category", "", ""],
        ["Measurement", "", "Item"],
        ["Left", "Right", "Name"],
        ["First section", "", ""],
        ["8", "15", "Alpha"],
        ["5 20%", "", "Beta"],
        ["", "9", "Gamma"],
        ["Final explanatory note", "", ""],
    ]
    return {"schema":"geometry-table-extraction-v1",
            "state":{"layout":[{"page_number":1,"page_bbox":[0,0,300,200],
                       "grids":[{"table_index":1,"bbox":[0,0,300,160],
                                 "row_count":8,"col_count":3,"cell_bboxes":rects}]}]},
            "pages":[{"page_number":1,"body_text":"","page_furniture":[],
                      "uncertain_fragments":[],"tables":[
                          {"table_index":1,"table_identifier":"T",
                           "title":"Title","context_lines":["Title","A relevant condition"],
                           "continues_previous":False,"header_rows":[1,2,3],
                           "rows":[{"row_index":i+1,"row_identifier":None,"cells":v}
                                   for i,v in enumerate(values)],"warnings":[]}]}]}


class CompactTableTests(unittest.TestCase):
    def test_headers_and_section(self):
        tables, audit = assemble_tables(grid_fixture())
        chunks = table_chunks(tables)
        t = tables[0]
        self.assertEqual(t["column_headers"], [["Measurement","Left"],["Measurement","Right"],["Item","Name"]])
        self.assertEqual(t["header_context"], ["Main category"])
        self.assertEqual([c["unit_type"] for c in chunks],
                         ["table_context","table_row","table_row","table_row","table_context"])
        self.assertEqual(chunks[0]["cells"][0]["column_headers"], [])
        self.assertEqual(chunks[0]["cells"][0]["column_indices"], [1,2,3])
        self.assertEqual(chunks[1]["preceding_context_rows"], [1])
        self.assertIn("First section", chunks[1]["text"])
        self.assertIn("A relevant condition", chunks[1]["text"])
        self.assertEqual(chunks[1]["text"].count("Title"), 1)
        self.assertIn("Final explanatory note", chunks[-1]["text"])

    def test_merged_value_not_assigned_to_leaf(self):
        tables, audit = assemble_tables(grid_fixture())
        c = table_chunks(tables)[2]
        self.assertEqual(len(c["cells"]), 2)  # no fabricated empty slot
        self.assertEqual(c["cells"][0]["column_indices"], [1,2])
        self.assertEqual(c["cells"][0]["column_headers"], [])
        self.assertEqual(c["cells"][0]["value"],"5 20%")
        self.assertIn("do not assign to individual columns", c["text"])
        self.assertTrue(any(w["type"]=="table_merged_cell_review" for w in audit))

    def test_actual_blank_cell_distinct_from_unavailable_slot(self):
        tables, _ = assemble_tables(grid_fixture())
        c = table_chunks(tables)[3]
        self.assertEqual(len(c["cells"]),3)
        self.assertEqual(c["cells"][0]["value"],"")
        self.assertIsNotNone(c["cells"][0]["bbox"])
        self.assertIn("[empty cell]",c["text"])

    def test_no_redundant_table_evidence_and_exact_cells(self):
        tables, _ = assemble_tables(grid_fixture())
        chunks = table_chunks(tables)
        self.assertTrue(tables[0]["header_evidence"])
        self.assertTrue(tables[0]["context_evidence"])
        for row,c in zip(tables[0]["rows"],chunks):
            expected = [(i+1, v, b) for i,(v,b) in enumerate(zip(row["values"],row["cell_bboxes"])) if b is not None]
            actual = [(cell["column_index"],cell["value"],cell["bbox"]) for cell in c["cells"]]
            self.assertEqual(expected,actual)
            self.assertTrue(all(k not in c for k in ("header_evidence","context_evidence","table_context","source_evidence")))
            self.assertEqual(c["char_count"],len(c["text"]))
            self.assertTrue(c["text"].strip())

    def test_unresolved_geometry_does_not_invent_labels(self):
        raw = grid_fixture()
        g = raw["state"]["layout"][0]["grids"][0]
        # Only outer bounds and one internal boundary are printed, not all
        # three leaves. Geometry cannot define the hidden boundary.
        for idx in (2,4,6):
            y0,y1=idx*20,(idx+1)*20
            g["cell_bboxes"][idx]=[[0,y0,200,y1],None,[200,y0,300,y1]]
            raw["pages"][0]["tables"][0]["rows"][idx]["cells"][1]=""
        t,audit=assemble_tables(raw)
        self.assertFalse(t[0]["header_mapping_resolved"])
        self.assertTrue(any(w["type"]=="table_header_mapping_review" for w in audit))
        c=table_chunks(t)[1]
        self.assertEqual(c["cells"][0]["column_indices"],[])
        self.assertEqual(c["cells"][0]["column_headers"],[])
        self.assertIn("column coverage unresolved", c["text"])


if __name__ == "__main__":
    unittest.main()
