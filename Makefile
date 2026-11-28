install:
	uv sync

run: install
	@uv run -m src

debug:
	@uv run python -m pdb -m src index

lint:
	@uv run flake8  src 
	@uv run mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs src

clean:
	find . -type d \( -name __pycache__ -o -name .mypy_cache -o -name .pytest_cache \) -prune -exec rm -rf {} +

server:
	@uv run -m src.api
