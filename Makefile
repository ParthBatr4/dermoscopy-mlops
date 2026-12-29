.PHONY: lint typecheck test smoke pipeline api ui

CONFIG ?= configs/base.yaml

lint:
	ruff check src tests

typecheck:
	mypy src

test:
	pytest

smoke:
	python -m dermoscopy.cli all --config configs/smoke.yaml

pipeline:
	python -m dermoscopy.cli all --config $(CONFIG)

api:
	uvicorn dermoscopy.deployment.api:app --host 127.0.0.1 --port 8000

ui:
	streamlit run src/dermoscopy/deployment/ui.py
