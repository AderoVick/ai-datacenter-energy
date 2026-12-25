"""How much carbon does each dollar buy? The proposed controller under different carbon prices.

    python experiments/carbon_price.py --reps 30 --workers 11

On the coal-margin grid, where the cheapest hours are often the dirtiest, runs the proposed
controller with internal carbon prices from $0 (cost only) to $400 per tonne, on the study's first
replicates, and writes results/raw_carbon_price.csv.gz: emissions, cost and energy per unit of work
against the status quo on the same world.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"

from dcflex.controllers import CONTROLLERS, plan_lp  # noqa: E402
from dcflex.sim import metrics, simulate  # noqa: E402
from dcflex.world import SCENARIOS, make_world  # noqa: E402

PRICES = [0, 25, 50, 100, 200, 400]
SCENARIO = "coal"
for _p in PRICES:   # registered at import, so that worker processes know them too
    CONTROLLERS[f"smpc_{_p}"] = (lambda p: (lambda o: plan_lp(o, "smpc", float(p))))(_p)


def _one(args):
    rep, price = args
    w = make_world(SCENARIOS[SCENARIO], rep)
    base = metrics(simulate(w, "asap"), w.scen.alpha)
    m = metrics(simulate(w, f"smpc_{price}"), w.scen.alpha)
    return {"scenario": SCENARIO, "rep": rep, "carbon_price": price,
            "carbon_change": 100 * (m["intensity"] / base["intensity"] - 1),
            "cost_change": 100 * (m["cost_unit"] / base["cost_unit"] - 1),
            "energy_change": 100 * (m["energy_unit"] / base["energy_unit"] - 1),
            "late_share": 100 * m["late_share"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = [(r, p) for r in range(args.reps) for p in PRICES]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_one, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "raw_carbon_price.csv.gz", index=False)
    print(df.groupby("carbon_price")[["carbon_change", "cost_change", "energy_change", "late_share"]].mean().round(2))


if __name__ == "__main__":
    main()
