"""One replicate of the simulation study: every controller on the same world, then every
verification design for the proposed controller.

``run_replicate(scenario, rep)`` returns two tables (lists of rows): ``runs``, the 28-day results of
every controller, and ``verify``, each design's estimate of the proposed controller's effect on
emissions per unit of work, its 90% interval and the true effect. Replicate r uses the same seed in
every scenario.
"""
from __future__ import annotations

import time

from .sim import metrics, simulate
from .verify import DESIGNS, intensity, verify_all
from .world import SCENARIOS, make_world

CONTROLLER_ORDER = ["asap", "cap", "threshold", "mpc", "smpc", "oracle"]
PROPOSED = "smpc"
LABELS = {
    "asap": "Status quo: run at once, full power",
    "cap": "Fixed 70% power cap",
    "threshold": "Carbon threshold rule",
    "mpc": "Model predictive control, point forecasts",
    "smpc": "Proposed: stochastic model predictive control",
    "oracle": "Perfect-forecast benchmark",
}
DESIGN_LABELS = {
    "before_after": "Before-after (14 + 14 days)",
    "baseline": "Regression energy baseline",
    "switch_1d": "Switchback, 1-day blocks",
    "switch_2d": "Switchback, 2-day blocks, 1-day washout",
    "switch_4d": "Switchback, 4-day blocks, 2-day washout",
    "pod_split": "Proposed: two pods, jobs randomised",
}


def run_replicate(scenario: str, rep: int, verify: bool = True) -> dict[str, list[dict]]:
    world = make_world(SCENARIOS[scenario], rep)
    runs, results = [], {}
    for ctrl in CONTROLLER_ORDER:
        t0 = time.perf_counter()
        run = simulate(world, ctrl)
        results[ctrl] = run
        m = metrics(run, world.scen.alpha)
        runs.append({"scenario": scenario, "rep": rep, "controller": ctrl, "seconds": time.perf_counter() - t0,
                     "grid_carbon": float(world.carbon[run.hours[run.window()]].mean()),
                     "grid_price": float(world.price[run.hours[run.window()]].mean()),
                     "temp": float(world.temp[run.hours[run.window()]].mean()), **m})
    rows = []
    if verify:
        truth = intensity(results[PROPOSED]) / intensity(results["asap"]) - 1
        t0 = time.perf_counter()
        est = verify_all(world, PROPOSED)
        secs = time.perf_counter() - t0
        for d in DESIGNS:
            rows.append({"scenario": scenario, "rep": rep, "design": d, "truth": truth, "seconds": secs, **est[d]})
    return {"runs": runs, "verify": rows}
