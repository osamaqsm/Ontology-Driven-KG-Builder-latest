"""No API calls; generic fixtures, including negative cases."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cell_validation import _review_row


class TestCellValidation(unittest.TestCase):
    def setUp(self):
        self.boxes = [[i*50, 0, (i+1)*50, 20] for i in range(4)]
        self.values = ["category alpha", "2/7", "eligible residents", "8"]
        self.native = ["category alpha", "", "2/7 eligible residents", "8"]

    def review(self, values=None, native=None, boxes=None, header=False, identifier="8"):
        native = self.native if native is None else native
        return _review_row(self.values if values is None else values,
                           native, [n or "" for n in native],
                           self.boxes if boxes is None else boxes,
                           is_header=header, row_identifier=identifier)

    def test_relocate_numeric_fragment(self):
        result, events = self.review()
        self.assertEqual(result, ["category alpha", "", "2/7\neligible residents", "8"])
        self.assertEqual(events[0]["action"], "relocated_numeric_fragment")
        self.assertEqual(self.values[1], "2/7")  # immutable original

    def test_good_row_unchanged(self):
        values = ["category alpha", "", "2/7 eligible residents", "8"]
        self.assertEqual(self.review(values=values), (values, []))

    def test_ambiguous_duplicate_number(self):
        result, events = self.review(native=["2/7 category alpha", "", self.native[2], "8"])
        self.assertEqual(result, self.values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_no_native_text_no_change(self):
        self.assertEqual(self.review(native=["", "", "", ""]), (self.values, []))

    def test_unrelated_text_not_moved(self):
        values = ["category alpha", "unrelated text", "eligible residents", "8"]
        result, events = self.review(values=values)
        self.assertEqual(result, values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_no_matching_word_anchors(self):
        result, events = self.review(native=["category alpha", "", "2/7 something else", "8"])
        self.assertEqual(result, self.values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_header_unchanged(self):
        result, events = self.review(header=True)
        self.assertEqual(result, self.values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_row_identifier_not_moved(self):
        result, events = self.review(identifier="2/7")
        self.assertEqual(result, self.values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_merged_slot_not_repaired(self):
        result, events = self.review(boxes=[None, *self.boxes[1:]])
        self.assertEqual(result, self.values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_nonadjacent_or_vertical_span_not_repaired(self):
        boxes = [b[:] for b in self.boxes]
        boxes[2][3] = 40
        result, events = self.review(boxes=boxes)
        self.assertEqual(result, self.values)
        self.assertEqual(events[0]["action"], "review_required")

    def test_missing_cells_are_review_only(self):
        values = ["category alpha", "", "", "8"]
        result, events = self.review(values=values)
        self.assertEqual(result, values)
        self.assertEqual(events[0]["action"], "review_required")


if __name__ == "__main__":
    unittest.main()
