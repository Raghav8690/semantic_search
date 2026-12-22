# RV Transactions — Semantic Search
#
# Quick start:
#   make setup     # venv + pip deps, frontend deps, .env from .env.example
#   make dev       # full-data benchmark index, backend (:8000) + frontend (:5173)
#
# Overrides (command line or environment):
#   make dev SEMANTIC_INDEX=rv_transactions_semantic_v2   # after 'make index INDEX=rv_transactions_semantic_v2'
#   make backend BACKEND_PORT=8000
#   make index INDEX=rv_transactions_semantic_v2 EMBEDDINGS=eval/artifacts/embeddings/vector_enriched_full_embeddings.npz ARGS="--limit 200034 --stride 1 --recreate"

SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON := .venv/bin/python
PYTHON_STAMP := .venv/.make-installed
FRONTEND := frontend
NODE_STAMP := $(FRONTEND)/node_modules/.make-installed

BACKEND_HOST   ?= 127.0.0.1
BACKEND_PORT   ?= 8000
BACKEND_PROXY_HOST ?= $(if $(filter 0.0.0.0,$(BACKEND_HOST)),127.0.0.1,$(BACKEND_HOST))
BACKEND_PROXY_TARGET := http://$(BACKEND_PROXY_HOST):$(BACKEND_PORT)
FRONTEND_HOST  ?= 127.0.0.1
FRONTEND_PORT  ?= 5173
SEMANTIC_INDEX ?= rv_vector_benchmark_dcad23b9c90c40769211934cf6314a20
INDEX          ?=
EMBEDDINGS     ?= eval/artifacts/embeddings/vector_enriched_embeddings.npz
EXPORT_INDEX   ?=
ARGS           ?=

.PHONY: help setup install check-env backend frontend dev build preview \
        export prepare index queries evaluate eval test health clean distclean

help: ## Show this help
	@echo "RV Transactions — Semantic Search"
	@echo ""
	@echo "  make setup   # .env + Python venv/deps + frontend deps"
	@echo "  make dev     # backend + frontend (Ctrl-C stops both)"
	@echo "  make backend / make frontend   # either server on its own"
	@echo "  make index INDEX=<destination>   # build a named index from an embeddings bundle"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "} {printf "  %-14s %s\n", $$1, $$2}'

.env:
	cp .env.example .env
	@echo "==> Created .env from .env.example — set ELASTICSEARCH_HOST in it before exporting/indexing."

check-env: .env
	@! grep -q PASTE_YOUR_ELASTICSEARCH_IP .env || \
		{ echo "error: set ELASTICSEARCH_HOST in .env (still the .env.example placeholder)"; exit 1; }

$(PYTHON_STAMP): requirements.txt
	@command -v uv >/dev/null 2>&1 || \
		{ echo "error: 'uv' not found — install it (https://docs.astral.sh/uv/) or create .venv manually, then re-run"; exit 1; }
	@test -x $(PYTHON) || uv venv .venv --python 3.14 --seed
	uv pip install --python $(PYTHON) -r requirements.txt
	@touch $@

$(NODE_STAMP): $(FRONTEND)/package-lock.json
	npm --prefix $(FRONTEND) ci
	@touch $@

setup: .env $(PYTHON_STAMP) $(NODE_STAMP) ## Install everything (.env, Python venv/deps, frontend deps)
	@if grep -q PASTE_YOUR_ELASTICSEARCH_IP .env; then \
		echo "WARNING: edit .env and set ELASTICSEARCH_HOST before 'make export' / 'make index'."; \
	fi
	@echo "Setup done. Run 'make dev' (index=$(SEMANTIC_INDEX))."

install: setup ## Alias for 'setup'

backend: check-env $(PYTHON_STAMP) ## Run FastAPI backend only (:8000)
	SEMANTIC_INDEX="$(SEMANTIC_INDEX)" $(PYTHON) -m uvicorn backend.main:app --host $(BACKEND_HOST) --port $(BACKEND_PORT)

frontend: $(NODE_STAMP) ## Run Vite frontend only (:5173)
	BACKEND_PROXY_TARGET="$(BACKEND_PROXY_TARGET)" npm --prefix $(FRONTEND) run dev -- --host $(FRONTEND_HOST) --port $(FRONTEND_PORT) --strictPort

dev: check-env $(PYTHON_STAMP) $(NODE_STAMP) ## Run backend + frontend together (Ctrl-C stops both)
	@echo "Backend:  http://$(BACKEND_HOST):$(BACKEND_PORT)  (SEMANTIC_INDEX=$(SEMANTIC_INDEX))"
	@echo "Frontend: http://$(FRONTEND_HOST):$(FRONTEND_PORT)"
	@SEMANTIC_INDEX="$(SEMANTIC_INDEX)" $(PYTHON) -m uvicorn backend.main:app --host $(BACKEND_HOST) --port $(BACKEND_PORT) & backend_pid=$$!; \
	BACKEND_PROXY_TARGET="$(BACKEND_PROXY_TARGET)" npm --prefix $(FRONTEND) run dev -- --host $(FRONTEND_HOST) --port $(FRONTEND_PORT) --strictPort & frontend_pid=$$!; \
	trap "kill $$backend_pid $$frontend_pid 2>/dev/null" EXIT; \
	trap "exit 130" INT; \
	trap "exit 143" TERM; \
	wait -n

build: $(NODE_STAMP) ## Build frontend for production
	npm --prefix $(FRONTEND) run build

preview: build ## Preview production frontend build
	BACKEND_PROXY_TARGET="$(BACKEND_PROXY_TARGET)" npm --prefix $(FRONTEND) run preview -- --host $(FRONTEND_HOST) --port $(FRONTEND_PORT) --strictPort

export: check-env $(PYTHON_STAMP) ## Export source index to exports/ (EXPORT_INDEX=rv_transactions, or ARGS="...")
	$(PYTHON) export.py $(if $(EXPORT_INDEX),--index $(EXPORT_INDEX)) $(ARGS)

prepare: $(PYTHON_STAMP) ## Prepare 10k enriched pilot input for Kaggle embedding
	$(PYTHON) -m eval.prepare_enriched_pilot $(ARGS)

index: check-env $(PYTHON_STAMP) ## Create semantic index from embeddings bundle (INDEX=..., EMBEDDINGS=..., ARGS="--recreate ...")
	@test -n "$(INDEX)" || { echo "error: pass INDEX=<destination> explicitly"; exit 1; }
	@test -f "$(EMBEDDINGS)" || \
		{ echo "error: embeddings bundle not found: $(EMBEDDINGS)"; \
		  echo "Run 'make prepare', embed exports/vector_enriched_input.jsonl with eval/notebooks/kaggle_enriched.ipynb, and save the bundle to that path (or pass EMBEDDINGS=...)."; exit 1; }
	$(PYTHON) -m pipeline.index_pilot --index "$(INDEX)" --embeddings "$(EMBEDDINGS)" $(ARGS)

queries: $(PYTHON_STAMP) ## Build judged eval query set from pilot docs
	SEMANTIC_INDEX="$(SEMANTIC_INDEX)" $(PYTHON) -m eval.make_queries $(ARGS)

evaluate: $(PYTHON_STAMP) ## Run keyword vs hybrid vs auto evaluation (Recall@10)
	SEMANTIC_INDEX="$(SEMANTIC_INDEX)" $(PYTHON) -m eval.evaluate $(ARGS)

eval: queries ## Build queries then evaluate
	$(MAKE) evaluate

test: $(PYTHON_STAMP) ## Run offline regression tests
	$(PYTHON) -m unittest discover -s tests -v

health: ## Check backend health endpoint
	curl -fsS http://$(BACKEND_HOST):$(BACKEND_PORT)/api/health; echo

clean: ## Remove build artifacts and __pycache__ (keeps .venv, node_modules, exports/)
	rm -rf $(FRONTEND)/dist $(FRONTEND)/*.tsbuildinfo __pycache__
	find backend pipeline eval tests -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

distclean: clean ## Remove .venv and frontend/node_modules too
	rm -rf .venv $(FRONTEND)/node_modules
