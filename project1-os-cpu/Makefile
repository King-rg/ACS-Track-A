PYTHON ?= python3
REPS ?= 8
.DEFAULT_GOAL := all
.PHONY: all build test benchmark plots reproduce
all build test benchmark plots reproduce:
	"$(PYTHON)" ../shared/pipeline.py project1-os-cpu $@ --reps $(REPS) $(if $(RUN_DIR),--run-dir "$(RUN_DIR)",)

