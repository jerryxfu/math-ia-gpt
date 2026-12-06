# Convenience targets. Each is one step of the protocol (docs/PROTOCOL.md), which is the reference.
# SMOKE=1 runs every step with --smoke (20 null trials; outputs flagged, excluded from tables).
.PHONY: install test lint inventory wpe wte cosine hidden sweep drawings tables figures readme baseline smoke

SMOKEFLAG := $(if $(SMOKE),--smoke,)

install:            ## torch CPU/MPS from the pytorch-cpu index
	uv sync --group dev

test:
	uv run pytest -q

lint:
	uv run ruff check .

inventory:          ## Step 0 → experiments/results/inventory.json
	uv run python -m experiments.inventory $(SMOKEFLAG)

wpe:                ## Step 1 → experiments/results/wpe.json (validation on the positional helix)
	uv run python -m experiments.fit_wpe $(SMOKEFLAG)

wte:                ## Step 2 → experiments/results/wte_{form}_{band}.json
	uv run python -m experiments.fit_wte --form bare $(SMOKEFLAG)
	uv run python -m experiments.fit_wte --form space $(SMOKEFLAG)

cosine:             ## Fig. 6 data → experiments/results/cosine_gap_wte_{form}.json
	uv run python -m experiments.cosine_gap --form bare $(SMOKEFLAG)
	uv run python -m experiments.cosine_gap --form space $(SMOKEFLAG)

hidden:             ## Step 3a → data/hidden/{A,B}_space.npz (needs torch + transformers)
	uv run python -m experiments.capture_hidden --template all

sweep:              ## Step 3b → experiments/results/sweep_{template}_{band}.json
	uv run python -m experiments.fit_sweep --template A $(SMOKEFLAG)
	uv run python -m experiments.fit_sweep --template B $(SMOKEFLAG)

drawings:           ## Headline drawing data on 10–99 → data/fitted/{wte_space,sweep_A}_band10-99.npz (checked against the result files; no result file written)
	uv run python -m experiments.fit_drawings $(SMOKEFLAG)

tables:             ## → outputs/tables/
	uv run python -m experiments.results_to_tables

figures:            ## → outputs/figures/
	uv run python -m experiments.viz

readme:             ## → README.md from docs/readme_template.md, every number read from the result files
	uv run python -m experiments.readme

baseline: test inventory wpe wte cosine hidden sweep drawings tables figures readme   ## the whole chain

smoke:              ## the same chain, quick and flagged
	$(MAKE) baseline SMOKE=1
