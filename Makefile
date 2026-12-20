VENV := .venv
BIN := $(VENV)/bin
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu

.PHONY: setup lint format test check ingest ingest-search ingest-metadata ingest-entities ingest-store index graph api neo4j-up neo4j-down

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
