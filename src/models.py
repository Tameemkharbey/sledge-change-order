"""Pydantic models for change order extraction with validation rules."""

from __future__ import annotations

import re
import logging
from datetime import date, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

VALID_APPROVAL_STATUSES = {
    "approved", "pending", "rejected", "revoked", "draft", "conditional",
}

VAGUE_PLACEHOLDERS = {
    "n/a", "na", "tbd", "unknown", "not specified", "none",
    "see attached", "various", "multiple", "refer to attachment",
}

DECREASE_TERMS = {"decrease", "reduction", "deduct", "credit", "subtract", "reduce", "deduction"}
INCREASE_TERMS = {"increase", "addition", "add", "extra", "additional", "supplement"}


class FieldResult(BaseModel):
    """Single extracted field with confidence scoring."""

    value: Any | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    needs_review: bool = False


class ChangeOrderExtraction(BaseModel):
    """Complete extraction result for a change order document."""

    project_name: FieldResult
    contract_number: FieldResult
    change_order_number: FieldResult
    date: FieldResult
    requested_by: FieldResult
    description: FieldResult
    amount: FieldResult
    schedule_impact_days: FieldResult
    approval_status: FieldResult

    # ------------------------------------------------------------------
    # Field-level validators (run before model_validator)
    # ------------------------------------------------------------------

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: FieldResult) -> FieldResult:
        """Verify date is parseable and not future-dated beyond 1 year."""
        if v.value is None:
            return v

        parsed: date | None = None
        formats = (
            "%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y",
            "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y",
            "%m/%d/%y",
        )
        for fmt in formats:
            try:
                parsed = datetime.strptime(str(v.value), fmt).date()
                break
            except ValueError:
                continue

        if parsed is None:
            v.confidence = max(0.0, v.confidence - 0.3)
            v.needs_review = True
            return v

        if parsed > date.today() + timedelta(days=365):
            v.confidence = max(0.0, v.confidence - 0.3)
            v.needs_review = True

        return v

    @field_validator("approval_status")
    @classmethod
    def validate_approval_status(cls, v: FieldResult) -> FieldResult:
        """Ensure approval status is a known value."""
        if v.value is None:
            return v
        if str(v.value).strip().lower() not in VALID_APPROVAL_STATUSES:
            v.needs_review = True
        return v

    # ------------------------------------------------------------------
    # Cross-field / model-wide validators
    # ------------------------------------------------------------------

    @model_validator(mode="after")
    def apply_cross_field_rules(self) -> ChangeOrderExtraction:
        # 1 — Amount / description contradiction
        self._check_amount_description_contradiction()

        # 2 — Heuristic confidence adjusters
        self._adjust_confidence_heuristics()

        # 3 — Confidence threshold: < 0.85 → needs_review
        for name in type(self).model_fields:
            fr: FieldResult = getattr(self, name)
            if fr.confidence < 0.85:
                fr.needs_review = True

        # 4 — Null handling: < 0.4 → value = null (never guess)
        for name in type(self).model_fields:
            fr: FieldResult = getattr(self, name)
            if fr.confidence < 0.4:
                fr.value = None
                fr.needs_review = True

        return self

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_amount_description_contradiction(self) -> None:
        desc_val = self.description.value
        amt_val = self.amount.value
        if desc_val is None or amt_val is None:
            return

        desc_lower = str(desc_val).lower()
        has_decrease = any(t in desc_lower for t in DECREASE_TERMS)
        has_increase = any(t in desc_lower for t in INCREASE_TERMS)

        try:
            amt_num = float(str(amt_val).replace(",", "").replace("$", ""))
        except (ValueError, TypeError):
            return

        if (has_decrease and amt_num > 0) or (has_increase and amt_num < 0):
            self.amount.confidence = max(0.0, self.amount.confidence - 0.2)
            self.amount.needs_review = True

    def _adjust_confidence_heuristics(self) -> None:
        """Post-LLM heuristic adjustments so confidence scores mean something."""
        for name in type(self).model_fields:
            fr: FieldResult = getattr(self, name)
            if fr.value is None:
                continue
            val_lower = str(fr.value).strip().lower()
            if val_lower in VAGUE_PLACEHOLDERS:
                fr.confidence = max(0.0, fr.confidence - 0.3)
                fr.needs_review = True

        # Boost amount confidence when it matches a currency pattern
        if self.amount.value is not None:
            amt_str = str(self.amount.value).strip()
            if re.match(r"^-?\$?[\d,]+\.?\d*$", amt_str):
                self.amount.confidence = min(1.0, self.amount.confidence + 0.05)

        # Boost date confidence when it matches a standard format
        if self.date.value is not None:
            d = str(self.date.value)
            if re.match(r"\d{4}-\d{2}-\d{2}", d) or re.match(r"\d{1,2}/\d{1,2}/\d{2,4}", d):
                self.date.confidence = min(1.0, self.date.confidence + 0.05)

        # Boost change-order-number confidence when it looks like a code
        if self.change_order_number.value is not None:
            co = str(self.change_order_number.value).strip()
            if re.match(r"^(CO-?|#)?\d+", co, re.IGNORECASE):
                self.change_order_number.confidence = min(1.0, self.change_order_number.confidence + 0.05)
