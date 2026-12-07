.PHONY: install install-llm install-dense serve eval eval-dense test lint format docker-build docker-run

install:
	pip install -e ".[dev]"

install-llm:
	pip install -e ".[dev,llm]"

install-dense:
	pip install -e ".[dev,dense]"

serve:
	uvicorn ragqa.api:app --reload

eval:
	python -m ragqa.evaluate

eval-dense:
	python -m ragqa.evaluate --dense

test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .

docker-build:
	docker build -t rag-docs-qa .

docker-run:
	docker run --rm -p 8000:8000 --env-file .env rag-docs-qa
