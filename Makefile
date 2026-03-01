.PHONY: install install-all lint typecheck format test mutation latency coverage docs constraints prompt-check train serve app notebooks docker-build docker-run compose-up compose-down dist clean

CONFIG ?= configs/default.yaml
TESTED_EXTRAS = dev report serve onnx gbm tune explain app

install:
	pip install -e ".[dev]"

install-all:
	pip install -e ".[dev,gbm,tune,explain,track,serve,viz,nn,report,app]"

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy

format:
	ruff check . --fix
	ruff format .

test:
	pytest -q

# Every change of a core formula must fail a unit test. Linux and macOS only.
mutation:
	python scripts/mutation.py

latency:
	python scripts/latency.py check

coverage:
	pytest -q --cov --cov-report=term-missing

docs:
	python scripts/docs.py write
	python scripts/docs.py check

# Needs uv. Run the tests with the new pins before committing them.
constraints:
	for v in 3.10 3.12; do \
		{ sed -n '/^#/p' constraints/python$$v.txt; \
		uv pip compile pyproject.toml $(addprefix --extra ,$(TESTED_EXTRAS)) \
			--upgrade --python-version $$v --python-platform linux \
			--no-annotate --no-header --quiet; } > constraints/python$$v.tmp \
		&& mv constraints/python$$v.tmp constraints/python$$v.txt || exit 1; \
	done
	python scripts/constraints.py check

prompt-check:
	credit-risk prompt-regression

train:
	credit-risk train --config $(CONFIG)

serve:
	uvicorn credit_risk.serving.api:create_app --factory --reload

app:
	streamlit run app/streamlit_app.py

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/02_validation_figures.ipynb

docker-build:
	docker build --target api --build-arg SOURCE_REVISION=$$(git rev-parse HEAD) -t credit-risk-api:latest .

docker-run:
	docker run --rm -p 8000:8000 -v $(PWD)/artifacts:/app/artifacts credit-risk-api:latest

compose-up:
	docker compose up --build -d

compose-down:
	docker compose down

dist:
	python -m build
	twine check --strict dist/*

clean:
	rm -rf artifacts .pytest_cache .ruff_cache .coverage coverage.xml htmlcov build dist *.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
