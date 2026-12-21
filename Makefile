PY ?= python

.PHONY: install install-ml lint typecheck test coverage demo api up down clean

install:
	$(PY) -m pip install -r requirements.txt -e ".[dev]"

install-ml:
	$(PY) -m pip install -r requirements-ml.txt

lint:
	ruff check src tests

typecheck:
	mypy src/entity_resolution

# Coverage flags deliberately live here, not in pytest addopts.
test:
	$(PY) -m pytest -q

coverage:
	$(PY) -m pytest -q --cov=entity_resolution --cov-report=term-missing --cov-report=xml

demo:
	$(PY) -m entity_resolution.batch --synthetic --records 2000 --out artifacts/demo_report.json

api:
	uvicorn entity_resolution.api:app --reload --port 8000

up:
	docker compose up --build -d

down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} +
