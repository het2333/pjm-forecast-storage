UV ?= uv
RUN = $(UV) run --frozen --extra training --extra tracking

.PHONY: setup data train backtest dispatch week all test serve
setup:
	$(UV) sync --frozen --extra training --extra tracking

data:
	$(RUN) gridcast data

train:
	$(RUN) gridcast train --track

backtest: train

dispatch:
	$(RUN) gridcast dispatch

week:
	$(RUN) gridcast week

all:
	$(MAKE) data
	$(MAKE) train
	$(MAKE) dispatch
	$(MAKE) week

test:
	$(RUN) pytest -q

serve:
	docker compose up --build -d
