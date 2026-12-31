"""Tests for document parser."""

import pytest
from pathlib import Path
from src.parser import parse_document

FIXTURES = Path(__file__).parent / "fixtures"


class TestPlainTextParsing:
    def test_reads_text_file(self):
        text = parse_document(str(FIXTURES / "sample_clean.txt"))
        assert len(text) > 0
        assert "Riverside Plaza" in text

    def test_reads_messy_file(self):
        text = parse_document(str(FIXTURES / "sample_messy.txt"))
        assert "asbestos" in text

    def test_reads_incomplete_file(self):
        text = parse_document(str(FIXTURES / "sample_incomplete.txt"))
        assert "concrete" in text


class TestErrorHandling:
    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            parse_document("/nonexistent/path/doc.txt")

    def test_directory_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not a file"):
            parse_document(str(tmp_path))


class TestPdfParsing:
    def test_pdf_returns_string(self):
        pdf = FIXTURES / "sample_change_order.pdf"
        if not pdf.exists():
            pytest.skip("No sample PDF in fixtures")
        text = parse_document(str(pdf))
        assert isinstance(text, str)
        assert len(text) > 0
