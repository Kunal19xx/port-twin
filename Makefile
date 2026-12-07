.PHONY: install lint type test data baseline
install:
	pip install -e ".[dev]"
lint:
	ruff check port_twin tests
type:
	mypy port_twin
test:
	pytest
data:
	python scripts/generate_data.py --out data/raw --seed 42
baseline:
	@echo "NOTE: port-twin CLI main() is not implemented yet; run via the Python API (see README)."
	port-twin run --config configs/baseline.yaml --reps 30 --out runs/baseline
