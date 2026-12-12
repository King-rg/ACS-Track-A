PYTHON ?= python3
REPS ?= 5
.DEFAULT_GOAL := all
.PHONY: all build test benchmark plots reproduce
all build test benchmark plots reproduce:
	"$(PYTHON)" ../shared/pipeline.py project3-membership $@ --reps $(REPS) $(if $(RUN_DIR),--run-dir "$(RUN_DIR)",)

