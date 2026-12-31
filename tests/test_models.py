"""Tests for Pydantic models and validation rules."""

import pytest
from src.models import FieldResult, ChangeOrderExtraction


def _field(value=None, confidence=0.9, needs_review=False):
    return FieldResult(value=value, confidence=confidence, needs_review=needs_review)


def _make_extraction(**overrides):
    defaults = {
        "project_name": _field("Test Project"),
        "contract_number": _field("C-001"),
        "change_order_number": _field("CO-1"),
        "date": _field("2025-01-15"),
        "requested_by": _field("John Doe"),
        "description": _field("Additional steel work"),
        "amount": _field(50000),
        "schedule_impact_days": _field(10),
        "approval_status": _field("approved"),
    }
    defaults.update(overrides)
    return ChangeOrderExtraction(**defaults)


class TestConfidenceThreshold:
    def test_high_confidence_no_review(self):
        result = _make_extraction()
        assert not result.project_name.needs_review

    def test_low_confidence_flags_review(self):
        result = _make_extraction(project_name=_field("Maybe This", confidence=0.6))
        assert result.project_name.needs_review

    def test_threshold_boundary(self):
        result = _make_extraction(project_name=_field("Test", confidence=0.85))
        assert not result.project_name.needs_review

        result = _make_extraction(project_name=_field("Test", confidence=0.84))
        assert result.project_name.needs_review


class TestNullHandling:
    def test_very_low_confidence_nulls_value(self):
        result = _make_extraction(project_name=_field("Guess", confidence=0.3))
        assert result.project_name.value is None
        assert result.project_name.needs_review

    def test_confidence_above_threshold_keeps_value(self):
        result = _make_extraction(project_name=_field("Real", confidence=0.5))
        assert result.project_name.value == "Real"


class TestAmountDescriptionContradiction:
    def test_decrease_description_positive_amount_flags(self):
        result = _make_extraction(
            description=_field("Cost reduction for removed scope"),
            amount=_field(5000, confidence=0.9),
        )
        assert result.amount.needs_review
        assert result.amount.confidence < 0.9

    def test_increase_description_negative_amount_flags(self):
        result = _make_extraction(
            description=_field("Additional work required"),
            amount=_field(-5000, confidence=0.9),
        )
        assert result.amount.needs_review

    def test_matching_direction_no_flag(self):
        result = _make_extraction(
            description=_field("Cost reduction for removed scope"),
            amount=_field(-5000, confidence=0.9),
        )
        assert not result.amount.needs_review


class TestDateValidation:
    def test_valid_date_passes(self):
        result = _make_extraction(date=_field("2025-01-15", confidence=0.95))
        assert not result.date.needs_review

    def test_unparseable_date_flags_review(self):
        result = _make_extraction(date=_field("not-a-date", confidence=0.9))
        assert result.date.needs_review

    def test_far_future_date_flags_review(self):
        result = _make_extraction(date=_field("2099-12-31", confidence=0.9))
        assert result.date.needs_review

    def test_null_date_no_error(self):
        result = _make_extraction(date=_field(None, confidence=0.0))
        assert result.date.value is None


class TestApprovalStatusValidation:
    @pytest.mark.parametrize("status", [
        "approved", "pending", "rejected", "revoked", "draft", "conditional",
    ])
    def test_valid_statuses(self, status):
        result = _make_extraction(approval_status=_field(status, confidence=0.95))
        assert not result.approval_status.needs_review

    def test_unknown_status_flags_review(self):
        result = _make_extraction(approval_status=_field("in progress", confidence=0.9))
        assert result.approval_status.needs_review


class TestHeuristicAdjusters:
    def test_vague_placeholder_penalized(self):
        result = _make_extraction(project_name=_field("TBD", confidence=0.9))
        assert result.project_name.needs_review
        assert result.project_name.confidence < 0.9

    def test_currency_pattern_boosts_amount(self):
        result = _make_extraction(amount=_field("$45,000.00", confidence=0.86))
        # boosted by 0.05 → 0.91
        assert result.amount.confidence > 0.86

    def test_co_number_pattern_boosts(self):
        result = _make_extraction(change_order_number=_field("CO-12", confidence=0.86))
        assert result.change_order_number.confidence > 0.86
