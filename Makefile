VENV := .venv
BIN := $(VENV)/bin
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu

.PHONY: setup lint format test check ingest ingest-search ingest-metadata ingest-entities ingest-store index graph api eval eval-generate eval-score ollama-restart neo4j-up neo4j-down frontend frontend-test frontend-samples

# On machines that are neither macOS nor equipped with an NVIDIA GPU, the
# CPU-only torch wheel is installed first; the pinned torch requirement is then
# already satisfied and the CUDA build is never downloaded.
setup:
	uv venv --python 3.12 --allow-existing $(VENV)
	@if [ "$$(uname -s)" != "Darwin" ] && ! command -v nvidia-smi >/dev/null 2>&1; then \
		echo "No NVIDIA GPU detected: installing CPU-only torch"; \
		uv pip install --python $(BIN)/python "$$(grep '^torch==' requirements.txt)" \
			--index-url $(TORCH_CPU_INDEX); \
	fi
	uv pip install --python $(BIN)/python -r requirements.txt -r requirements-dev.txt
	mkdir -p data/raw data/cache data/processed

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

test:
	$(BIN)/pytest

check:
	$(BIN)/python -m scripts.check_services

ingest-search:
	$(BIN)/python -m ingestion.s01_search_pubmed --condition pcos $(ARGS)

ingest-metadata:
	$(BIN)/python -m ingestion.s02_fetch_metadata --condition pcos $(ARGS)

ingest-entities:
	$(BIN)/python -m ingestion.s03_fetch_entities --condition pcos $(ARGS)

ingest-store:
	$(BIN)/python -m ingestion.s04_build_store --condition pcos $(ARGS)

index:
	$(BIN)/python -m ingestion.s05_embed_index --condition pcos $(ARGS)

graph:
	$(BIN)/python -m ingestion.s07_build_graph --condition pcos $(ARGS)

eval:
	$(BIN)/python -m backend.evaluation.run_eval $(ARGS)

# Two stages that never run together: generation needs MedCPT, Pinecone and Neo4j; scoring
# needs only the local judge and the query encoder.
eval-generate:
	$(BIN)/python -m backend.evaluation.run_eval --only-generate $(ARGS)

eval-score:
	$(BIN)/python -m backend.evaluation.run_eval --only-score $(ARGS)

# Sets the judge's Ollama settings and restarts the app; needed again after a reboot.
ollama-restart:
	sh scripts/ollama_restart.sh

api:
	$(BIN)/uvicorn backend.main:app --reload --reload-dir backend --port 8000

ingest:
	$(MAKE) ingest-search
	$(MAKE) ingest-metadata
	$(MAKE) ingest-entities
	$(MAKE) ingest-store

neo4j-up:
	@docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop and retry"; exit 1; }
	docker compose up -d --wait --wait-timeout 120 neo4j

neo4j-down:
	docker compose down

frontend/node_modules: frontend/package-lock.json
	cd frontend && npm ci
	@touch frontend/node_modules

# Serves the UI on http://localhost:5173 and proxies /api to the backend on port 8000.
frontend: frontend/node_modules
	cd frontend && npm run dev

frontend-test: frontend/node_modules
	cd frontend && npm run lint
	cd frontend && npm run format:check
	cd frontend && npm run typecheck
	cd frontend && npm test

# Regenerates the committed sample snapshot in frontend/public/sample/ from the local caches.
frontend-samples:
	$(BIN)/python -m scripts.export_frontend_samples $(ARGS)
