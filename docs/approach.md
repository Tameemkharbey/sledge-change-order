# Approach & Design Decisions

## Architecture

**Schema-driven extraction**: Pydantic defines the output contract, the LLM fills it, and validators enforce business rules as a separate layer. This separates concerns — the LLM does extraction, the code does validation — so each can be tested and improved independently.

**Pipeline flow**: `PDF/text → parser → clean text → extractor → LLM → raw JSON → Pydantic validation → validated JSON`

## Technology Choices

**pymupdf4llm** — Fast, zero-cost, produces layout-aware markdown from PDFs. Handles tables, columns, and headers better than raw PyMuPDF text extraction. Does NOT perform OCR — scanned PDFs with no embedded text layer will return empty results.

**`response_format: {"type": "json_object"}`** — Guarantees the LLM returns valid JSON. Chosen over `client.beta.chat.completions.parse()` (OpenAI's structured outputs beta) because the task requires running against any OpenAI-compatible API via `LLM_BASE_URL`. Many providers (vLLM, Ollama, LiteLLM) support `json_object` mode but not the beta structured outputs endpoint.

**Single LLM call per document** — All nine fields are extracted in one call rather than per-field. This is 9× cheaper and avoids inconsistencies between fields (e.g., the amount must match the description's intent).

## How Confidence Scores Work

LLM self-reported confidence is poorly calibrated — models tend toward 0.85–0.95 regardless of actual certainty. We address this with a **hybrid approach**:

1. **LLM initial estimate** — The prompt instructs the model to score based on how explicitly each value appears in the text, not on general knowledge. This provides a reasonable starting signal.

2. **Heuristic adjusters** — Post-extraction code modifies confidence based on evidence:
   - Vague/placeholder values ("TBD", "N/A", "unknown") → penalize by 0.3
   - Amount matches a currency pattern (`$45,000.00`) → boost by 0.05
   - Date matches a standard format (`YYYY-MM-DD`, `MM/DD/YYYY`) → boost by 0.05
   - Change order number matches expected patterns (`CO-12`, `#3`) → boost by 0.05
   - Description says "decrease" but amount is positive (or vice versa) → penalize amount by 0.2

3. **Threshold rules** — After adjustments:
   - Confidence < 0.85 → `needs_review = true` (flag for human review)
   - Confidence < 0.4 → `value = null` (never guess)

**Why this works**: The heuristic layer catches the cases where LLM confidence is miscalibrated. A model might report 0.9 confidence for a value of "TBD" — the heuristic drops it to 0.6 and flags it. Conversely, a cleanly formatted currency value gets a small boost because the structural evidence is strong. The confidence score is not a probability; it's a **triage signal** — high means ship it, medium means a human should check, low means we don't have it.

**How to verify**: Run the pipeline on the included sample documents. The clean document should produce all high-confidence fields with no review flags. The messy document should flag the amount (contradiction between "reduced" and the negative sign is consistent, so no flag there) and catch lower-confidence fields. The incomplete document should return mostly null values with needs_review set.

## Failure Modes

1. **Scanned PDFs with no text layer** — pymupdf4llm extracts embedded text; it does NOT perform OCR. A scanned-only PDF returns empty text. The pipeline detects this and returns all-null results with `needs_review: true`. To handle scanned docs, integrate an OCR step (e.g., `pymupdf`'s `page.get_textpage_ocr()` or Tesseract).

2. **Handwritten annotations** — Text extraction cannot read handwriting. Would require a vision/multimodal model approach (send the PDF as an image).

3. **Multi-page change orders** — All pages are concatenated into one string. This works but loses page-boundary context. Very large documents (>32k characters) are truncated with a warning.

4. **Non-standard formats** — Change orders vary between companies. The prompt describes fields semantically ("the dollar amount of the change") rather than by position, so it handles varied layouts. Edge cases: change orders embedded in email chains, multi-change-order documents, or forms in non-English languages.

5. **Amount parsing ambiguity** — "$45,000" vs "45,000.00" vs "forty-five thousand dollars" — LLMs handle these well, but written-out numbers may get lower confidence. The currency-pattern heuristic boosts numeric formats.

6. **LLM hallucination** — The model may "see" a project name that isn't there. Mitigations: the prompt explicitly says "NEVER guess", confidence scoring flags uncertain values, and the null-on-low-confidence rule discards weak extractions.

7. **API provider differences** — Different models behind `LLM_BASE_URL` may produce different JSON structures. The Pydantic model enforces the schema, and the retry mechanism gives the model one chance to correct itself.

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Confidence threshold at 0.85 | Standard for document extraction; below this, human review catches more errors than it costs |
| Null over guessing | Explicitly required by the task; a wrong value is worse than a missing one in construction documents |
| One retry max | Diminishing returns: if two attempts fail, the input is likely the problem, not the model |
| `json_object` over `beta.parse()` | Provider compatibility — the task says "so we can run it with our own key" |
| Heuristic confidence adjusters | Makes confidence scores defensible; purely LLM-reported scores are not |
| Temperature 0.0 | Extraction is deterministic — we want the same output for the same input |
| Text quality gate | Avoids wasting an LLM call on OCR garbage or corrupted files |
