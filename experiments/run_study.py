"""Run the full simulation study and write the raw replicate tables to results/.

    python experiments/run_study.py --reps base=100,coal=100,busy=100,tight=100 --verify base,busy --workers 11

Each replicate simulates 28 days of a 1,000-accelerator facility under every controller, on the
same weather, grid and job stream, then (for the scenarios named in --verify) measures the proposed
controller's savings with every verification design. Replicate r uses the same seed in every
scenario, so the scenarios differ only in what the scenario changes. Any replicate can be rerun on
its own with dcflex.study.run_replicate(scenario, r).

A checkpoint is written every 20 replicates. If a run is interrupted, --resume keeps the replicates
in the checkpoint and runs only the rest; the results are the same as an uninterrupted run's.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one BLAS thread per worker process

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dcflex.study import CONTROLLER_ORDER, PROPOSED, run_replicate  # noqa: E402
from dcflex.verify import DESIGNS  # noqa: E402
from dcflex.world import SCENARIOS  # noqa: E402

RESULTS = ROOT / "results"
TABLES = ("runs", "verify")


def _job(args):
    try:
        return run_replicate(*args)
    except Exception as err:  # name the replicate, so it can be rerun on its own
        raise RuntimeError(f"replicate {args} failed: {err!r}") from err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default="base=100,coal=100,busy=100,tight=100",
                    help="replicates: one number for every scenario, or scenario=number pairs")
    ap.add_argument("--verify", default="base,busy", help="scenarios in which to run the verification designs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true",
                    help="keep the replicates in results/ from an interrupted run and run only the rest")
    args = ap.parse_args()
    if "=" in args.reps:
        reps = {k: int(v) for k, v in (p.split("=") for p in args.reps.split(","))}
    else:
        reps = {s: int(args.reps) for s in SCENARIOS}
    verify = set(filter(None, args.verify.split(",")))
    scenarios = [s for s in SCENARIOS if s in reps]
    # the slowest replicates (with verification) first, so that the pool finishes together
    jobs = sorted(((s, r, s in verify) for s in scenarios for r in range(reps[s])), key=lambda j: (not j[2], j[1]))
    tables = {k: [] for k in TABLES}
    RESULTS.mkdir(exist_ok=True)
    partial_meta = RESULTS / "run_meta.partial.json"
    seconds_before = 0.0
    if args.resume and all((RESULTS / f"raw_{k}.partial.csv.gz").exists() for k in TABLES):
        for k in TABLES:
            try:
                tables[k] = pd.read_csv(RESULTS / f"raw_{k}.partial.csv.gz").to_dict("records")
            except pd.errors.EmptyDataError:
                tables[k] = []
        done = {(row["scenario"], int(row["rep"])) for row in tables["runs"]}
        jobs = [j for j in jobs if j[:2] not in done]
        if partial_meta.exists():
            seconds_before = float(json.loads(partial_meta.read_text())["seconds"])
        print(f"resuming: {len(done)} replicates kept, {len(jobs)} to run", flush=True)

    def write(suffix=""):
        for k, rows in tables.items():
            pd.DataFrame(rows).to_csv(RESULTS / f"raw_{k}{suffix}.csv.gz", index=False)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, out in enumerate(ex.map(_job, jobs, chunksize=1), 1):
            for k in TABLES:
                tables[k] += out[k]
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} replicates, {time.perf_counter() - t0:.0f} s", flush=True)
                if i < len(jobs):  # a checkpoint, removed when the run completes
                    write(".partial")
                    partial_meta.write_text(json.dumps({"seconds": seconds_before + time.perf_counter() - t0}))
    write()
    for k in TABLES:
        (RESULTS / f"raw_{k}.partial.csv.gz").unlink(missing_ok=True)
    partial_meta.unlink(missing_ok=True)
    meta = dict(reps=reps, scenarios=scenarios, verified=sorted(verify), controllers=CONTROLLER_ORDER,
                proposed=PROPOSED, designs=DESIGNS, seconds=round(seconds_before + time.perf_counter() - t0, 1),
                workers=args.workers, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__)
    (RESULTS / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print("done", meta)


if __name__ == "__main__":
    main()
