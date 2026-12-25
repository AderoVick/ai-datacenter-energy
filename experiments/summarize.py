"""Summarise the raw replicate tables in results/.

Reads results/raw_runs.csv.gz and results/raw_verify.csv.gz (run_study.py writes them) and writes

* results/summary_controllers.csv: by scenario and controller, the mean change against the status quo
  in emissions, cost and energy per unit of work (paired by replicate), with Monte Carlo standard
  errors; late jobs; share of work done under a power cap; share of the perfect-foresight saving;
* results/summary_designs.csv: by scenario and verification design, the bias, error and 90%
  interval coverage and width of the estimated change in emissions per unit of work;
* results/key_numbers.json: the study's size and run time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"

from dcflex.study import CONTROLLER_ORDER  # noqa: E402
from dcflex.verify import DESIGNS  # noqa: E402
from dcflex.world import SCENARIOS  # noqa: E402


def _mse(x):
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else np.nan


def controllers(runs: pd.DataFrame) -> pd.DataFrame:
    base = runs[runs.controller == "asap"].set_index(["scenario", "rep"])
    oracle = runs[runs.controller == "oracle"].set_index(["scenario", "rep"])
    point = runs[runs.controller == "mpc"].set_index(["scenario", "rep"])
    rows = []
    for (s, c), g in runs.groupby(["scenario", "controller"], sort=False):
        g = g.set_index(["scenario", "rep"])
        b, o = base.loc[g.index], oracle.loc[g.index]
        d_int = 100 * (g.intensity / b.intensity - 1)
        d_cost = 100 * (g.cost_unit / b.cost_unit - 1)
        d_en = 100 * (g.energy_unit / b.energy_unit - 1)
        d_work = 100 * (g.work / b.work - 1)       # training work done inside the window (the rest carries over)
        d_useful = 100 * (g.useful / b.useful - 1)
        d_point = 100 * (g.intensity - point.loc[g.index].intensity) / b.intensity
        cost_point = 100 * (g.cost_unit - point.loc[g.index].cost_unit) / b.cost_unit
        captured = 100 * (b.intensity - g.intensity) / (b.intensity - o.intensity)
        rows.append({
            "scenario": s, "controller": c, "reps": len(g),
            "carbon_change": d_int.mean(), "carbon_change_se": _mse(d_int),
            "carbon_change_p10": d_int.quantile(0.1), "carbon_change_p90": d_int.quantile(0.9),
            "cost_change": d_cost.mean(), "cost_change_se": _mse(d_cost),
            "cost_change_p10": d_cost.quantile(0.1), "cost_change_p90": d_cost.quantile(0.9),
            "energy_change": d_en.mean(), "energy_change_se": _mse(d_en),
            "work_change": d_work.mean(), "work_change_min": d_work.min(),
            "useful_change": d_useful.mean(), "late_months": int((g.late_share > 0).sum()),
            "vs_point": d_point.mean(), "vs_point_se": _mse(d_point),
            "cost_vs_point": cost_point.mean(), "cost_vs_point_se": _mse(cost_point),
            "oracle_share": captured.median(),
            "intensity": g.intensity.mean(), "cost_unit": g.cost_unit.mean(), "energy_unit": g.energy_unit.mean(),
            "carbon_t": g.carbon_t.mean(), "cost": g.cost.mean(), "energy_mwh": g.energy_mwh.mean(),
            "late_share": 100 * g.late_share.mean(), "late_share_max": 100 * g.late_share.max(),
            "late_hours": g.late_hours[g.late_share > 0].mean() if (g.late_share > 0).any() else 0.0,
            "capped_share": 100 * g.capped_share.mean(), "pue": g.pue.mean(), "peak_kw": g.peak_kw.mean(),
            "curtail": g.curtail.mean(), "seconds": g.seconds.mean(),
            "grid_carbon": g.grid_carbon.mean(), "grid_price": g.grid_price.mean(),
        })
    out = pd.DataFrame(rows)
    out["scenario"] = pd.Categorical(out.scenario, [s for s in SCENARIOS if s in set(out.scenario)], ordered=True)
    out["controller"] = pd.Categorical(out.controller, CONTROLLER_ORDER, ordered=True)
    return out.sort_values(["scenario", "controller"]).reset_index(drop=True)


def designs(ver: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, d), g in ver.groupby(["scenario", "design"], sort=False):
        err = 100 * (g.estimate - g.truth)
        cover = (g.lo <= g.truth) & (g.truth <= g.hi)
        rows.append({
            "scenario": s, "design": d, "reps": len(g),
            "truth": 100 * g.truth.mean(), "estimate": 100 * g.estimate.mean(),
            "bias": err.mean(), "bias_se": _mse(err), "sd": err.std(ddof=1),
            "rmse": float(np.sqrt((err ** 2).mean())), "mae": float(err.abs().mean()),
            "coverage": 100 * cover.mean(), "coverage_se": 100 * float(np.sqrt(cover.mean() * (1 - cover.mean()) / len(g))),
            "width": 100 * (g.hi - g.lo).mean(),
            "wrong_sign": 100 * float((np.sign(g.estimate) != np.sign(g.truth)).mean()),
            "within_2pt": 100 * float((err.abs() <= 2).mean()),
        })
    out = pd.DataFrame(rows)
    out["design"] = pd.Categorical(out.design, DESIGNS, ordered=True)
    out["scenario"] = pd.Categorical(out.scenario, [s for s in SCENARIOS if s in set(out.scenario)], ordered=True)
    return out.sort_values(["scenario", "design"]).reset_index(drop=True)


def main() -> None:
    runs = pd.read_csv(RESULTS / "raw_runs.csv.gz")
    ver = pd.read_csv(RESULTS / "raw_verify.csv.gz")
    sc, sd = controllers(runs), designs(ver)
    sc.to_csv(RESULTS / "summary_controllers.csv", index=False)
    sd.to_csv(RESULTS / "summary_designs.csv", index=False)
    meta = json.loads((RESULTS / "run_meta.json").read_text())
    reps = runs.groupby("scenario").rep.nunique().to_dict()
    key = {"reps": {s: int(reps[s]) for s in SCENARIOS if s in reps},
           "verified": {s: int(ver[ver.scenario == s].rep.nunique()) for s in SCENARIOS if s in set(ver.scenario)},
           "simulations": int(len(runs)), "minutes": round(meta["seconds"] / 60), "workers": meta["workers"],
           "seconds_per_replicate": meta["seconds"] * meta["workers"] / max(len(runs) / len(CONTROLLER_ORDER), 1)}
    (RESULTS / "key_numbers.json").write_text(json.dumps(key, indent=2))
    pd.set_option("display.width", 200)
    print(sc[["scenario", "controller", "carbon_change", "carbon_change_se", "cost_change", "energy_change",
              "late_share", "capped_share", "oracle_share"]].round(2).to_string(index=False))
    print(sd[["scenario", "design", "truth", "bias", "rmse", "coverage", "width", "wrong_sign"]].round(2).to_string(index=False))
    print(key)


if __name__ == "__main__":
    main()
