.PHONY: extract setup test lint schema clean

setup:
	pip install -r requirements.txt

extract:
	@python -m src.main $(FILE)

test:
	pytest tests/ -v

lint:
	ruff check src/ tests/

schema:
	python -c "import json; from src.models import ChangeOrderExtraction; json.dump(ChangeOrderExtraction.model_json_schema(), open('schema/change_order_schema.json','w'), indent=2)"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache
