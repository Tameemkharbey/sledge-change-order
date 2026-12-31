"""Tests for LLM-based extraction with mocked API calls."""

import json
from unittest.mock import MagicMock, patch

import pytest
from src.extractor import extract_change_order, _empty_result


def _mock_llm_response(data: dict) -> MagicMock:
    """Build a mock OpenAI completion response."""
    message = MagicMock()
    message.content = json.dumps(data)
    choice = MagicMock()
    choice.message = message
    completion = MagicMock()
    completion.choices = [choice]
    return completion


CLEAN_RESPONSE = {
    "project_name": {"value": "Riverside Plaza", "confidence": 0.95, "needs_review": False},
    "contract_number": {"value": "GC-2024-0847", "confidence": 0.95, "needs_review": False},
    "change_order_number": {"value": "CO-012", "confidence": 0.98, "needs_review": False},
    "date": {"value": "2025-03-15", "confidence": 0.95, "needs_review": False},
    "requested_by": {"value": "Martinez & Sons Structural Engineering", "confidence": 0.92, "needs_review": False},
    "description": {"value": "Additional foundation reinforcement", "confidence": 0.90, "needs_review": False},
    "amount": {"value": 87450.00, "confidence": 0.95, "needs_review": False},
    "schedule_impact_days": {"value": 14, "confidence": 0.93, "needs_review": False},
    "approval_status": {"value": "approved", "confidence": 0.97, "needs_review": False},
}

PARTIAL_RESPONSE = {
    "project_name": {"value": None, "confidence": 0.0, "needs_review": False},
    "contract_number": {"value": None, "confidence": 0.0, "needs_review": False},
    "change_order_number": {"value": None, "confidence": 0.1, "needs_review": False},
    "date": {"value": None, "confidence": 0.0, "needs_review": False},
    "requested_by": {"value": "Rick", "confidence": 0.5, "needs_review": False},
    "description": {"value": "Switching concrete spec from 4000 to 5000 PSI", "confidence": 0.85, "needs_review": False},
    "amount": {"value": 1200, "confidence": 0.4, "needs_review": False},
    "schedule_impact_days": {"value": None, "confidence": 0.0, "needs_review": False},
    "approval_status": {"value": None, "confidence": 0.0, "needs_review": False},
}


class TestCleanExtraction:
    @patch("src.extractor._create_client")
    def test_all_fields_extracted(self, mock_client_fn):
        client = MagicMock()
        client.chat.completions.create.return_value = _mock_llm_response(CLEAN_RESPONSE)
        mock_client_fn.return_value = client

        result = extract_change_order("Some change order text...")

        assert result.project_name.value == "Riverside Plaza"
        assert result.amount.value == 87450.00
        assert result.approval_status.value == "approved"

    @patch("src.extractor._create_client")
    def test_high_confidence_no_review_flags(self, mock_client_fn):
        client = MagicMock()
        client.chat.completions.create.return_value = _mock_llm_response(CLEAN_RESPONSE)
        mock_client_fn.return_value = client

        result = extract_change_order("Some change order text...")

        for name in type(result).model_fields:
            fr = getattr(result, name)
            if fr.confidence >= 0.85:
                assert not fr.needs_review, f"{name} should not need review"


class TestPartialExtraction:
    @patch("src.extractor._create_client")
    def test_missing_fields_are_null(self, mock_client_fn):
        client = MagicMock()
        client.chat.completions.create.return_value = _mock_llm_response(PARTIAL_RESPONSE)
        mock_client_fn.return_value = client

        result = extract_change_order("Memo about concrete...")

        assert result.project_name.value is None
        assert result.contract_number.value is None
        assert result.project_name.needs_review

    @patch("src.extractor._create_client")
    def test_low_confidence_fields_flagged(self, mock_client_fn):
        client = MagicMock()
        client.chat.completions.create.return_value = _mock_llm_response(PARTIAL_RESPONSE)
        mock_client_fn.return_value = client

        result = extract_change_order("Memo about concrete...")

        assert result.requested_by.needs_review  # confidence 0.5 < 0.85


class TestRetryLogic:
    @patch("src.extractor._create_client")
    def test_retries_on_first_failure(self, mock_client_fn):
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            Exception("Invalid JSON"),
            _mock_llm_response(CLEAN_RESPONSE),
        ]
        mock_client_fn.return_value = client

        result = extract_change_order("Some text")

        assert result.project_name.value == "Riverside Plaza"
        assert client.chat.completions.create.call_count == 2

    @patch("src.extractor._create_client")
    def test_returns_null_after_both_fail(self, mock_client_fn):
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("API down")
        mock_client_fn.return_value = client

        result = extract_change_order("Some text")

        for name in type(result).model_fields:
            fr = getattr(result, name)
            assert fr.value is None
            assert fr.needs_review


class TestTextQualityGate:
    def test_empty_text_returns_null(self):
        result = extract_change_order("")
        assert result.project_name.value is None
        assert result.project_name.needs_review

    def test_garbage_text_returns_null(self):
        garbage = "\x00\x01\x02" * 100
        result = extract_change_order(garbage)
        assert result.project_name.value is None
