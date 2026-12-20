# Local development. Run `make` to see the targets.

-include .env
export

WHYDIFF_PG_PORT ?= 5433
WHYDIFF_PG_URI ?= postgresql://whydiff:whydiff@localhost:$(WHYDIFF_PG_PORT)/whydiff
WHYDIFF_TEST_PG_URI ?= postgresql://whydiff:whydiff@localhost:$(WHYDIFF_PG_PORT)/whydiff_test

.DEFAULT_GOAL := help
.PHONY: help setup up down reset logs psql test test-fast lint fmt demo demo-api demo-duckdb demo-cross-db

help: ## show this help
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  make %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## create .venv with all dev dependencies, and .env if missing
	uv sync --locked --group dev
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")

up: ## start Postgres and wait until it is healthy
	docker compose up -d --wait

down: ## stop the databases (data is kept)
	docker compose down

reset: ## delete all database data and start fresh (re-runs the init scripts)
	docker compose down -v
	docker compose up -d --wait

logs: ## follow database logs
	docker compose logs -f

psql: ## open psql in the demo database
	docker compose exec postgres psql -U whydiff -d whydiff

test: ## run all tests, including Postgres (needs `make up`)
	uv run --locked pytest

test-fast: ## run tests without Postgres
	WHYDIFF_TEST_PG_URI= uv run --locked pytest -m "not postgres"

lint: ## Ruff, mypy and Pyright, as in CI
	uv run --locked ruff check src tests examples
	uv run --locked ruff format --check src tests examples
	uv run --locked mypy
	uv run --locked pyright

fmt: ## format code and fix lint issues
	uv run --locked ruff format src tests examples
	uv run --locked ruff check --fix src tests examples

demo: ## diff the demo tables; pass flags with ARGS, e.g. make demo ARGS=-v
	-uv run --locked whydiff diff "$(WHYDIFF_PG_URI)" public.orders "$(WHYDIFF_PG_URI)" public.orders_v2 \
		--key id --allow-insecure-source --allow-insecure-target $(ARGS)

demo-api: ## the same diff from Python (examples/demo.py), with logging
	-uv run --locked python examples/demo.py --allow-insecure-transport $(ARGS)

demo-duckdb: ## compare two tables in a temporary DuckDB database
	@uv run --locked python examples/demo_duckdb.py duckdb $(ARGS)

demo-cross-db: ## compare the local PostgreSQL demo with DuckDB (needs make up)
	@uv run --locked python examples/demo_duckdb.py postgres $(ARGS)
