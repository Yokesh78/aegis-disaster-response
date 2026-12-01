.PHONY: demo eval test lint typecheck serve clean

PYTHON ?= python

demo:
	$(PYTHON) run_pipeline.py

eval:
	$(PYTHON) -m eval.evaluate

test:
	$(PYTHON) -m pytest --cov=. --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check .

typecheck:
	$(PYTHON) -m mypy agents damage data eval geo perception viz config.py schemas.py run_pipeline.py

serve:
	$(PYTHON) -m uvicorn viz.app:app --host 0.0.0.0 --port 8080

clean:
	rm -rf outputs/* .cache/ .pytest_cache/ .mypy_cache/ .ruff_cache/
