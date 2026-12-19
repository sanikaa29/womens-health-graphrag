VENV := .venv
BIN := $(VENV)/bin
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu

.PHONY: setup lint format test neo4j-up neo4j-down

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

neo4j-up:
	@echo "neo4j-up: not implemented yet"

neo4j-down:
	@echo "neo4j-down: not implemented yet"
