# Change-Order Extraction Pipeline

CLI pipeline that extracts structured data from construction change-order documents (PDF or plain text) and outputs validated JSON with per-field confidence scores.

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

make setup
```

## Configuration

Create a `.env` file or export these environment variables:

```bash
LLM_API_KEY=your-api-key
LLM_BASE_URL=https://your-llm-provider/v1
LLM_MODEL=gpt-4o          # optional, defaults to gpt-4o
```

## Usage

```bash
make extract FILE=path/to/change_order.pdf
make extract FILE=path/to/change_order.txt
```

Output is validated JSON to stdout:

```json
{
  "project_name": {
    "value": "Riverside Plaza Mixed-Use Development",
    "confidence": 0.95,
    "needs_review": false
  },
  "amount": {
    "value": 87450.0,
    "confidence": 0.95,
    "needs_review": false
  }
}
```

Add `--verbose` for debug logging (sent to stderr):

```bash
python -m src.main path/to/document.pdf --verbose
```

## Testing

```bash
make test
```

Tests mock all LLM calls — no API key needed to run them.

## Project Structure

```
├── src/
│   ├── models.py       # Pydantic models + validation rules
│   ├── parser.py       # PDF/text → clean string
│   ├── extractor.py    # text → LLM → validated JSON
│   └── main.py         # CLI entry point
├── tests/
│   ├── test_models.py     # Validation rule tests
│   ├── test_parser.py     # Parser tests
│   ├── test_extractor.py  # Mocked extraction tests
│   └── fixtures/          # Sample documents
├── schema/
│   └── change_order_schema.json  # Auto-generated JSON Schema
├── docs/
│   └── approach.md    # Design decisions & failure modes
└── Makefile
```

## Sample Outputs

Real LLM-generated outputs are committed in `tests/fixtures/outputs/`:

- `sample_clean_output.json` — well-structured change order (all fields extracted)
- `sample_messy_output.json` — faxed document with negative amount
- `sample_incomplete_output.json` — informal memo (most fields null, flagged for review)
- `sample_pdf_output.json` — PDF change order

## JSON Schema

Auto-generate from the Pydantic model:

```bash
make schema
```

## Confidence Scoring

Confidence is not purely LLM self-reported. After extraction, heuristic adjusters modify scores based on structural evidence:

- **< 0.85** → `needs_review: true` (human should verify)
- **< 0.4** → `value: null` (too uncertain to keep)
- Vague values like "TBD" or "N/A" are penalized
- Amount/description contradictions are flagged
- Dates and amounts matching standard patterns get a small boost

See [docs/approach.md](docs/approach.md) for the full explanation of how confidence scores work.
