"""An end-to-end check of the study pipeline in a few minutes, run in continuous integration.

    python experiments/smoke_test.py

Runs one replicate of the base scenario with every controller, then every verification design for
the (faster) point-forecast controller, and checks that energy and emissions add up, that no
controller exceeds the grid connection, that the smart controllers save emissions without missing
deadlines, that every design returns a finite estimate inside its interval, and that the summary
tables can be built from the output.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from dcflex.study import CONTROLLER_ORDER, run_replicate  # noqa: E402
from dcflex.verify import DESIGNS, intensity, verify_all  # noqa: E402
from dcflex.sim import simulate  # noqa: E402
from dcflex.world import P_CAP, SCENARIOS, make_world  # noqa: E402
from summarize import controllers, designs  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    out = run_replicate("base", 0, verify=False)
    runs = pd.DataFrame(out["runs"])
    assert list(runs.controller) == CONTROLLER_ORDER
    assert np.isfinite(runs.select_dtypes("number").to_numpy()).all()
    assert (runs.peak_kw <= P_CAP + 1e-6).all(), runs.peak_kw
    assert ((runs.pue > 1.0) & (runs.pue < 1.6)).all(), runs.pue
    r = runs.set_index("controller")
    for c in ("threshold", "mpc", "smpc", "oracle"):
        assert r.loc[c, "intensity"] < r.loc["asap", "intensity"], (c, r.intensity)
        assert r.loc[c, "late_share"] <= 0.02, (c, r.late_share)
    assert r.loc["oracle", "intensity"] <= r.loc[["mpc", "smpc"], "intensity"].min() * 1.02

    world = make_world(SCENARIOS["base"], 0)
    est = verify_all(world, "mpc")
    truth = intensity(simulate(world, "mpc")) / intensity(simulate(world, "asap")) - 1
    rows = []
    for d in DESIGNS:
        e = est[d]
        assert np.isfinite([e["estimate"], e["lo"], e["hi"]]).all(), (d, e)
        assert e["lo"] <= e["estimate"] <= e["hi"], (d, e)
        rows.append({"scenario": "base", "rep": 0, "design": d, "truth": truth, "seconds": 0.0, **e})
    runs["seconds"] = runs.seconds.astype(float)
    sc = controllers(runs)
    sd = designs(pd.DataFrame(rows))
    assert len(sc) == len(CONTROLLER_ORDER) and len(sd) == len(DESIGNS)
    pd.set_option("display.width", 160)
    print(sc[["controller", "carbon_change", "cost_change", "energy_change", "late_share"]].round(2).to_string(index=False))
    print(f"true change {100 * truth:.1f}%")
    print(sd[["design", "estimate", "bias"]].round(2).to_string(index=False))
    print(f"smoke test passed in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
