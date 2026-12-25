"""Export the hour-by-hour runs that the website's demo replays, and the example used in Figure 1.

    python experiments/export_demo.py --workers 6

Re-simulates six of the study's worlds (base replicates 0-2 and replicate 0 of the other scenarios)
under every controller and writes results/demo.json: each world's grid, weather and inference demand,
and each controller's accelerators by power level, facility power and 28-day totals; plus, from
results/raw_verify.csv.gz, what every verification design estimated in those worlds and the error
of every design in every replicate of the study.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"

from dcflex.sim import metrics, simulate  # noqa: E402
from dcflex.study import CONTROLLER_ORDER, DESIGN_LABELS, LABELS  # noqa: E402
from dcflex.verify import DESIGNS  # noqa: E402
from dcflex.world import END, LEVELS, N_GPU, P_CAP, SCENARIOS, START, make_world, overhead  # noqa: E402

WORLDS = [("base", 0), ("base", 1), ("base", 2), ("coal", 0), ("busy", 0), ("tight", 0)]
KPI = ("intensity", "cost_unit", "energy_unit", "carbon_t", "cost", "energy_mwh", "late_share", "capped_share",
       "pue", "work", "useful")


def _one(args):
    scen, rep, ctrl = args
    w = make_world(SCENARIOS[scen], rep)
    run = simulate(w, ctrl)
    sl = run.window()
    m = metrics(run, w.scen.alpha)
    return args, {"gpus": [np.round(run.gpus[sl, k], 3).tolist() for k in range(len(LEVELS))],
                  "kw": np.round(run.energy[sl], 3).tolist(),
                  "kpi": {k: round(float(m[k]), 9) for k in KPI}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = [(s, r, c) for s, r in WORLDS for c in CONTROLLER_ORDER]
    with ProcessPoolExecutor(args.workers) as ex:
        runs = dict(ex.map(_one, jobs))
    ver = pd.read_csv(RESULTS / "raw_verify.csv.gz")
    study = pd.read_csv(RESULTS / "raw_runs.csv.gz").set_index(["scenario", "rep", "controller"], verify_integrity=True)
    for key, entry in runs.items():
        entry["study_intensity"] = float(study.at[key, "intensity"])
    worlds = []
    for s, r in WORLDS:
        w = make_world(SCENARIOS[s], r)
        hrs = slice(START, END)
        v = ver[(ver.scenario == s) & (ver.rep == r)]
        worlds.append({
            "scenario": s, "rep": r, "alpha": w.scen.alpha,
            "carbon": np.round(1000 * w.carbon[hrs], 3).tolist(),       # kg/MWh
            "price": np.round(w.price[hrs], 1).tolist(),
            "temp": np.round(w.temp[hrs], 1).tolist(),
            "pue": np.round(1 + overhead(w.temp[hrs]), 3).tolist(),
            "infer": np.round(w.infer[hrs], 3).tolist(),
            "runs": {c: runs[(s, r, c)] for c in CONTROLLER_ORDER},
            "verify": None if v.empty else {
                "truth": round(float(v.truth.iloc[0]), 5),
                "designs": {d.design: {k: round(float(getattr(d, k)), 5) for k in ("estimate", "lo", "hi")}
                            for d in v.itertuples()}},
        })
    errors = {}
    for s in sorted(set(ver.scenario)):
        errors[s] = {d: np.round(100 * (g.estimate - g.truth), 2).tolist()
                     for d, g in ver[ver.scenario == s].groupby("design")}
    demo = {
        "levels": LEVELS.tolist(), "n_gpu": N_GPU, "p_cap": P_CAP, "hours": END - START, "start_weekday": 0,
        "scenarios": {k: v.label for k, v in SCENARIOS.items()},
        "controllers": [{"key": c, "label": LABELS[c]} for c in CONTROLLER_ORDER],
        "designs": [{"key": d, "label": DESIGN_LABELS[d]} for d in DESIGNS],
        "worlds": worlds, "errors": errors,
    }
    out = RESULTS / "demo.json"
    out.write_text(json.dumps(demo, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
