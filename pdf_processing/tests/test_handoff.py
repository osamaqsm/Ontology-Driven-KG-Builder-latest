"""Offline smoke tests for the restored dual-path PDF handoff.

No real OpenAI/Gemini traffic and no user-specific statute assumptions.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dual_path import run as acquire_text
from pdf_ocr import OCRPage, OCRBatch
from pdf_text_extractor.api import extract_pdf, ExtractionConfig


class PDFHandoffSmokeTests(unittest.TestCase):
    def test_digital_page_needs_no_vlm(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            pdf = folder / 'text.pdf'
            with pymupdf.open() as doc:
                doc.new_page().insert_text((45, 75), 'This is a legal sample with readable digital text.')
                doc.save(pdf)
            text_result = extract_pdf(pdf)
            self.assertEqual(len(text_result.pages), 1)
            self.assertIn('legal sample', text_result.pages[0]['text'])
            with patch('dual_path.transcribe', side_effect=AssertionError('VLM should not be called')):
                acquire_text(pdf, folder / 'out', preference='auto', get_vlm=lambda: None,
                             batch_size=2, max_pages=None, dpi=140)
            source = json.loads((folder / 'out' / 'ocr_pages.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(source['source_method'], 'python_digital_text')
            self.assertIn('legal sample', source['text'])
            routing = json.loads((folder / 'out' / 'page_routing.json').read_text(encoding='utf-8'))
            self.assertEqual(routing['pages'][0]['route'], 'digital')

    def test_scanned_page_routes_to_vlm_without_calling_live_api(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            pdf = folder / 'image.pdf'
            with pymupdf.open() as source:
                source.new_page().insert_text((45, 75), 'Source image-only text')
                png = source[0].get_pixmap(dpi=100).tobytes('png')
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_image(page.rect, stream=png)
                doc.save(pdf)
            self.assertFalse(extract_pdf(pdf).pages[0]['text'])
            mock_batch = OCRBatch(pages=[OCRPage(page_number=1, text='Source image-only text',
                                                  uncertain_fragments=[])])
            with patch('dual_path.transcribe', return_value=mock_batch) as mock_ocr:
                acquire_text(pdf, folder / 'out', preference='auto', get_vlm=lambda: None,
                             batch_size=2, max_pages=None, dpi=140)
            self.assertEqual(mock_ocr.call_count, 1)
            source = json.loads((folder / 'out' / 'ocr_pages.jsonl').read_text(encoding='utf-8'))
            self.assertEqual(source['source_method'], 'vlm_ocr')
            routing = json.loads((folder / 'out' / 'page_routing.json').read_text(encoding='utf-8'))
            self.assertEqual(routing['pages'][0]['route'], 'vlm')

    def test_old_modes_only_no_hybrid(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            pdf = folder / 'text.pdf'
            with pymupdf.open() as doc:
                doc.new_page().insert_text((50, 70), 'Readable page')
                doc.save(pdf)
            with self.assertRaisesRegex(ValueError, 'Unknown extraction route'):
                acquire_text(pdf, folder / 'out', preference='hybrid', get_vlm=lambda: None,
                             batch_size=2, max_pages=None, dpi=140)


if __name__ == '__main__':
    unittest.main()
