"""CLI entry point: make extract FILE=<path>."""

import json
import logging
import sys

from dotenv import load_dotenv

from src.extractor import extract_change_order
from src.parser import parse_document


def main() -> None:
    load_dotenv()

    logging.basicConfig(
        level=logging.DEBUG if "--verbose" in sys.argv else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    args = [a for a in sys.argv[1:] if a != "--verbose"]

    if not args:
        print("Usage: python -m src.main <file_path> [--verbose]", file=sys.stderr)
        sys.exit(1)

    file_path = args[0]
    text = parse_document(file_path)
    result = extract_change_order(text)
    print(json.dumps(result.model_dump(), indent=2, default=str))


if __name__ == "__main__":
    main()
