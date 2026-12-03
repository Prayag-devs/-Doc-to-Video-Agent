PYTHON ?= $(shell if [ -x backend/.venv/bin/python ]; then echo backend/.venv/bin/python; elif [ -x backend/.venv/Scripts/python.exe ]; then echo backend/.venv/Scripts/python.exe; else echo python3; fi)

.PHONY: test lint demo calibrate up down build

test:
	cd backend && ../$(PYTHON) -m pytest
	cd frontend && npm test

lint:
	cd backend && ../$(PYTHON) -m ruff check app spikes && ../$(PYTHON) -m mypy app
	cd frontend && npm run typecheck && npm run build

demo:
	cd backend && ../$(PYTHON) -m app.cli.demo --out ../artifacts/demo

calibrate:
	cd backend && ../$(PYTHON) -m app.cli.calibrate --output ../calibration.json

up:
	docker compose -f docker/compose.yml up --build

down:
	docker compose -f docker/compose.yml down

build:
	cd frontend && npm run build
