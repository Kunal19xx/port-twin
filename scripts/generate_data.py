"""CLI: generate a synthetic raw dataset. Usage: python scripts/generate_data.py --out data/raw --seed 42"""
import argparse, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from port_twin.config import GeneratorConfig
from port_twin.data.generator import generate_all, write_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--berths", type=int, default=4)
    ap.add_argument("--scale", type=float, default=0.15, help="container_scale; 1.0 = realistic move counts")
    ap.add_argument("--vpd", type=float, default=2.5, help="vessels per day")
    a = ap.parse_args()
    cfg = GeneratorConfig(seed=a.seed, horizon_days=a.days, n_berths=a.berths, container_scale=a.scale, vessels_per_day=a.vpd)
    tables, params = generate_all(cfg)
    write_dataset(tables, params, a.out)
    print({k: len(v) for k, v in tables.items()})
