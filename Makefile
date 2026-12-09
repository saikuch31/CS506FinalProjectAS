PYTHON ?= .venv/bin/python
KERNEL := cs506-project

.PHONY: all setup data run test

all: data run

run: data_big/cleaning_log.json
	$(PYTHON) -m ipykernel install --sys-prefix --name $(KERNEL) --display-name "Python (CS506 .venv)"
	$(PYTHON) -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=$(KERNEL) --ExecutePreprocessor.timeout=-1 --output-dir=results --output=polymarket_all.executed.ipynb polymarket_all.ipynb

setup:
	python3.14 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

data: data_big/cleaning_log.json

data_big/cleaning_log.json: build_dataset.py
	$(PYTHON) build_dataset.py --start 2025-11-01 --end 2025-11-30 \
		--category Sports Politics Culture Tech --max-events 100000 --lookback-days 30 --out data_big

test:
	$(PYTHON) -m pytest tests/
