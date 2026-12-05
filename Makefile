.PHONY: run test bench ui lint sync clean

sync:
	uv sync --frozen

run:
	uv run --frozen bond-engine run-all

test:
	cargo test --locked
	uv run --frozen pytest -v

bench:
	uv run --frozen bond-engine bench --count 100000

ui:
	uv run --frozen bond-engine serve --port 8000

lint:
	uv run --frozen ruff check src tests
	uv run --frozen mypy src tests

clean:
	rm -rf artifacts .pytest_cache .ruff_cache .mypy_cache target
