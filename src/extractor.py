"""LLM-based extraction of structured change-order data."""

import json
import logging
import os
import re

from openai import OpenAI

from src.models import ChangeOrderExtraction, FieldResult

logger = logging.getLogger(__name__)

MAX_DOCUMENT_CHARS = int(os.environ.get("MAX_DOCUMENT_CHARS", "32000"))
USE_MOCK = os.environ.get("LLM_MOCK", "").lower() in ("1", "true", "yes")

SYSTEM_PROMPT = """\
You are an expert at extracting structured data from construction change order documents.

For each field below, return an object with three keys:
  "value"  — the extracted value, or null if NOT explicitly stated in the document.
  "confidence" — float 0.0–1.0 representing how explicitly the value appears:
      1.0  = clearly and unambiguously stated
      0.7–0.9 = stated but could be misinterpreted
      0.4–0.6 = inferred from context, not explicitly stated
      0.0–0.3 = barely any evidence
  "needs_review" — always set to false (post-processing will adjust).

Fields to extract:
  project_name         — name of the construction project
  contract_number      — contract identifier / number
  change_order_number  — change order number or identifier
  date                 — date of the change order (format YYYY-MM-DD)
  requested_by         — person or entity that requested the change
  description          — description of the change / work
  amount               — dollar amount (positive = cost increase, negative = decrease)
  schedule_impact_days — integer days of schedule impact (0 if none stated)
  approval_status      — one of: approved, pending, rejected, revoked, draft, conditional

Rules:
  • NEVER guess. If the field is absent, set value to null.
  • For amount: positive = cost increase, negative = cost decrease.
  • Confidence reflects evidence in the text, not your general knowledge.
  • Return ONLY a JSON object with the nine keys above."""


def _build_user_prompt(text: str) -> str:
    return f"Extract structured data from this change order document:\n\n---\n{text}\n---"


def _create_client() -> OpenAI:
    api_key = os.environ.get("LLM_API_KEY")
    base_url = os.environ.get("LLM_BASE_URL")
    if not api_key or not base_url:
        raise EnvironmentError(
            "LLM_API_KEY and LLM_BASE_URL environment variables are required."
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def _get_model() -> str:
    return os.environ.get("LLM_MODEL", "gpt-4o")


def _empty_result() -> ChangeOrderExtraction:
    null = FieldResult(value=None, confidence=0.0, needs_review=True)
    return ChangeOrderExtraction(
        project_name=null, contract_number=null,
        change_order_number=null, date=null,
        requested_by=null, description=null,
        amount=null, schedule_impact_days=null,
        approval_status=null,
    )


def _call_llm(
    client: OpenAI,
    text: str,
    correction: str | None = None,
) -> ChangeOrderExtraction:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(text)},
    ]
    if correction:
        messages.append({
            "role": "user",
            "content": (
                "Your previous response had validation errors:\n"
                f"{correction}\n"
                "Fix them and respond with valid JSON."
            ),
        })

    completion = client.chat.completions.create(
        model=_get_model(),
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.0,
    )

    raw = completion.choices[0].message.content
    logger.debug("Raw LLM response: %s", raw)

    data = json.loads(raw)
    return ChangeOrderExtraction(**data)


def extract_change_order(text: str) -> ChangeOrderExtraction:
    """Extract structured change-order data from document text.

    Uses an OpenAI-compatible LLM, validates with Pydantic, retries once
    on failure, and returns an all-null result if both attempts fail.
    """
    if not text or not text.strip():
        logger.warning("Empty document text — returning null result.")
        return _empty_result()

    # Text quality gate
    printable_ratio = sum(c.isprintable() or c.isspace() for c in text) / len(text)
    if printable_ratio < 0.6:
        logger.warning(
            "Low text quality (%.0f%% printable). Possible OCR failure.",
            printable_ratio * 100,
        )
        return _empty_result()

    # Truncate oversized documents
    if len(text) > MAX_DOCUMENT_CHARS:
        logger.warning(
            "Document exceeds %d chars — truncating to stay within context window.",
            MAX_DOCUMENT_CHARS,
        )
        text = text[:MAX_DOCUMENT_CHARS]

    if USE_MOCK:
        logger.info("Using mock extraction (LLM_MOCK=1).")
        return _mock_extract(text)

    client = _create_client()

    try:
        return _call_llm(client, text)
    except Exception as exc:
        logger.warning("First extraction attempt failed: %s — retrying.", exc)
        try:
            return _call_llm(client, text, correction=str(exc))
        except Exception as retry_exc:
            logger.error("Retry also failed: %s — returning null result.", retry_exc)
            return _empty_result()


def _mock_extract(text: str) -> ChangeOrderExtraction:
    """Rule-based extraction using regex patterns. No LLM needed.

    Useful for development, CI, and demo runs without an API key.
    Produces realistic but imperfect results — a real LLM does better
    on messy documents.
    """
    t = text

    def _search(patterns: list[str], flags: int = re.IGNORECASE) -> tuple[str | None, float]:
        for p in patterns:
            m = re.search(p, t, flags)
            if m:
                return m.group(1).strip(), 0.85
        return None, 0.0

    project, pc = _search([
        r"(?:project|proj\.?\s*name)\s*[:\-—]\s*(.+)",
        r"(?:^|\n)\s*project\s*[:\-]\s*(.+)",
    ])

    contract, cc = _search([
        r"(?:contract\s*(?:no|number|#|num)\.?)\s*[:\-—]\s*([\w\-]+)",
        r"(?:ref|reference)\s*[:\-—]\s*([\w\-]+)",
    ])

    co_num, cnc = _search([
        r"(?:change\s*order\s*(?:no|number|#|num)?\.?)\s*[:\-—]?\s*#?\s*([A-Z]*\-?\d+)",
    ])

    date_val, dc = _search([
        r"(?:date|submitted|dated)\s*[:\-—]\s*(\S+(?:\s+\d{1,2},?\s+\d{4})?)",
    ])

    requested, rc = _search([
        r"(?:requested\s*by|from|submitted\s*by)\s*[:\-—]\s*(.+)",
    ])

    desc_val, dsc = None, 0.0
    desc_m = re.search(
        r"(?:description|scope|change)[:\-—\s]*(?:of\s+change)?[:\-—]?\s*\n([\s\S]{10,300}?)(?:\n\s*\n|\n[A-Z])",
        t, re.IGNORECASE,
    )
    if desc_m:
        desc_val = " ".join(desc_m.group(1).split())
        dsc = 0.80

    amount_val: float | None = None
    amt_conf = 0.0
    amt_m = re.search(r"[\$]\s*([\-]?[\d,]+\.?\d*)", t)
    if not amt_m:
        amt_m = re.search(r"(?:amount|cost|net\s*change|additional\s*cost)\s*[:\-—]\s*\$?\s*([\-]?[\d,]+\.?\d*)", t, re.IGNORECASE)
    if amt_m:
        raw = amt_m.group(1).replace(",", "")
        try:
            amount_val = float(raw)
            amt_conf = 0.88
        except ValueError:
            pass
    # Check for negative signal in text
    if amount_val and amount_val > 0:
        neg_signal = re.search(r"(?:reduc|decrease|deduct|credit)", t, re.IGNORECASE)
        if neg_signal:
            amount_val = -abs(amount_val)

    sched_val: int | None = None
    sched_conf = 0.0
    sched_m = re.search(r"(?:schedule|impact|additional|delay|extend)\s*[^.]*?(\d+)\s*(?:calendar\s+|work\s+)?days?\b", t, re.IGNORECASE)
    if not sched_m:
        sched_m = re.search(r"(?:additional|extra)\s+days?\s*(?:required|needed)?[:\-—]\s*(\d+)", t, re.IGNORECASE)
    if not sched_m:
        sched_m = re.search(r"(\d+)\s*(?:calendar\s+|work\s+)?days?\s*(?:added|delay|impact|extension)", t, re.IGNORECASE)
    if sched_m:
        sched_val = int(sched_m.group(1))
        sched_conf = 0.80

    status_val, sc_ = _search([
        r"(?:status|approval)\s*[:\-—]\s*([\w\s]+?)(?:\n|\(|$)",
    ])
    if status_val:
        sl = status_val.lower()
        known = {"approved", "pending", "rejected", "revoked", "draft", "conditional"}
        matched = [s for s in known if s in sl]
        if matched:
            status_val = matched[0]
            sc_ = 0.88
        else:
            sc_ = 0.5

    return ChangeOrderExtraction(
        project_name=FieldResult(value=project, confidence=pc),
        contract_number=FieldResult(value=contract, confidence=cc),
        change_order_number=FieldResult(value=co_num, confidence=cnc),
        date=FieldResult(value=date_val, confidence=dc),
        requested_by=FieldResult(value=requested, confidence=rc),
        description=FieldResult(value=desc_val, confidence=dsc),
        amount=FieldResult(value=amount_val, confidence=amt_conf),
        schedule_impact_days=FieldResult(value=sched_val, confidence=sched_conf),
        approval_status=FieldResult(value=status_val, confidence=sc_),
    )
