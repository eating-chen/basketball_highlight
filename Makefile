.PHONY: help install data train train-extra compare review predict test lint
.DEFAULT_GOAL := help
PYTHON := uv run --locked --extra detection python
GAMES ?= 5
MODEL ?= 5

help:
	@echo 'make install | data | train | train-extra | compare | review | test | lint'
	@echo 'make predict SOURCE=game.MP4 OUT=reports/highlights/game.mp4 [MODEL=5]'

install:
	uv sync --locked --extra detection

data:
	$(PYTHON) -m basketball.dataset

train:
	$(PYTHON) -m basketball.modeling.train --train $(GAMES)

train-extra:
	$(PYTHON) -m basketball.modeling.train --train 5 --extra-negatives

compare:
	$(PYTHON) -m basketball.modeling.compare

review:
	$(PYTHON) -m basketball.review_ranges

predict:
	@test -n "$(SOURCE)" && test -n "$(OUT)" || { echo "Set SOURCE and OUT"; exit 2; }
	$(PYTHON) highlights.py predict "$(SOURCE)" --model "$(MODEL)" --out "$(OUT)"

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	uv run --locked --extra detection ruff check .
