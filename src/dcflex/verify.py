"""How would an operator know what a new controller saves? Six ways to measure it, against the truth.

The quantity to estimate is the relative change in emissions per accelerator-hour of useful work
(training plus inference) if the facility ran the new controller B instead of the status quo A
for the 28-day window. In a simulation the truth is known: run the same world twice. In a real
facility only one of the two can run at any moment, so each design below runs the world once and
estimates the change from what it observes.

* ``before_after``  A for 14 days, then B for 14 days; compare the two halves.
* ``baseline``      the same data, analysed as energy-savings verification usually is: a regression
                    of hourly facility energy on work, inference and cooling-degree hours, fitted
                    under A, predicts what A would have used given B's hours of work; emissions of
                    both are booked at the hourly marginal intensity.
* ``switch_1d``     a switchback: A and B alternate in randomly ordered one-day blocks.
* ``switch_2d``     two-day blocks, the first day of each block discarded (washout).
* ``switch_4d``     four-day blocks, the first two days of each block discarded.
* ``pod_split``     the proposed design: the cluster is split into two pods of equal size, each
                    submitted job goes to a pod at random, one pod runs A and the other B for the
                    whole window, under the same weather and the same grid.

The designs that compare different days (before-after and the switchbacks) divide each day's
emissions by what its work would have emitted at that day's average marginal grid intensity, the
adjustment an analyst would make for the grid's day-to-day swings; the pods share their days and
need none.

Intervals are 90% percentile bootstrap intervals that respect the dependence between neighbouring
days: moving blocks of days within each period (before-after, baseline), whole blocks within each
arm (switchbacks), and moving blocks of days resampled jointly for the two pods (pod split).
"""
from __future__ import annotations

import numpy as np

from .sim import Run, simulate
from .world import START, WINDOW, World, rng_for

DESIGNS = ["before_after", "baseline", "switch_1d", "switch_2d", "switch_4d", "pod_split"]
DAYS = WINDOW // 24
N_BOOT = 1000
LEVEL = 0.90


def daily(run: Run, what: str) -> np.ndarray:
    x = getattr(run, what)[run.window()]
    return x.reshape(DAYS, 24).sum(1)


def useful_daily(run: Run) -> np.ndarray:
    return daily(run, "work") + daily(run, "infer")


def expected_daily(run: Run, world: World) -> np.ndarray:
    """Useful work of each day times the day's average marginal grid intensity: what the day's work
    would have emitted at the grid average. Dividing by it removes most of the day-to-day swings in
    the grid, which otherwise swamp any comparison of different days."""
    grid = world.carbon[run.hours[run.window()]].reshape(DAYS, 24).mean(1)
    return useful_daily(run) * grid


def intensity(run: Run) -> float:
    sl = run.window()
    return run.carbon[sl].sum() / (run.work[sl].sum() + run.infer[sl].sum())


def _mbb_index(rng, n: int, block: int, reps: int) -> np.ndarray:
    """Moving-block bootstrap: day indices for `reps` resamples of n days."""
    nb = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    return idx


def _ci(boot: np.ndarray) -> tuple[float, float]:
    a = (1 - LEVEL) / 2
    return float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def before_after(world: World, ctrl: str, rng) -> tuple[dict, Run]:
    half = START + WINDOW // 2
    run = simulate(world, schedule=lambda t: "asap" if t < half else ctrl)
    c, u = daily(run, "carbon"), expected_daily(run, world)
    h = DAYS // 2
    est = (c[h:].sum() / u[h:].sum()) / (c[:h].sum() / u[:h].sum()) - 1
    ia, ib = _mbb_index(rng, h, 3, N_BOOT), _mbb_index(rng, h, 3, N_BOOT) + h
    boot = (c[ib].sum(1) / u[ib].sum(1)) / (c[ia].sum(1) / u[ia].sum(1)) - 1
    return {"estimate": est, **dict(zip(("lo", "hi"), _ci(boot)))}, run


def baseline(world: World, run: Run, rng) -> dict:
    """Regression baseline on the before-after run (fit on the first half, predict the second)."""
    sl = run.window()
    hrs = np.arange(START, START + WINDOW)
    energy, work, inf = run.energy[sl], run.work[sl], run.infer[sl]
    cdh = np.maximum(world.temp[hrs] - 16.0, 0.0)
    X = np.column_stack([np.ones_like(work), work, inf, cdh, work * cdh, inf * cdh])
    carb = world.carbon[hrs]
    h = DAYS // 2

    def hours(days):
        return (np.asarray(days)[:, None] * 24 + np.arange(24)[None, :]).ravel()

    def estimate(fit_days, test_days):
        fit, test = hours(fit_days), hours(test_days)
        beta, *_ = np.linalg.lstsq(X[fit], energy[fit], rcond=None)
        pred = X[test] @ beta
        return (carb[test] * energy[test]).sum() / (carb[test] * pred).sum() - 1

    est = estimate(np.arange(h), np.arange(h, DAYS))
    ia, ib = _mbb_index(rng, h, 3, 400), _mbb_index(rng, h, 3, 400) + h
    boot = np.array([estimate(a, b) for a, b in zip(ia, ib)])
    return {"estimate": est, **dict(zip(("lo", "hi"), _ci(boot)))}


def switchback(world: World, ctrl: str, block_days: int, washout_days: int, rng) -> dict:
    nb = DAYS // block_days
    arm = rng.permutation(np.arange(nb) % 2 == 0) if nb % 2 == 0 else rng.permutation(
        np.concatenate([np.arange(nb - 1) % 2 == 0, [rng.random() < 0.5]]))
    by_hour = np.repeat(arm, block_days * 24)
    run = simulate(world, schedule=lambda t: ctrl if by_hour[t - START] else "asap")
    c = daily(run, "carbon").reshape(nb, block_days)[:, washout_days:].sum(1)
    u = expected_daily(run, world).reshape(nb, block_days)[:, washout_days:].sum(1)
    b, a = np.flatnonzero(arm), np.flatnonzero(~arm)
    est = (c[b].sum() / u[b].sum()) / (c[a].sum() / u[a].sum()) - 1
    ib = b[rng.integers(0, b.size, size=(N_BOOT, b.size))]
    ia = a[rng.integers(0, a.size, size=(N_BOOT, a.size))]
    boot = (c[ib].sum(1) / u[ib].sum(1)) / (c[ia].sum(1) / u[ia].sum(1)) - 1
    return {"estimate": est, **dict(zip(("lo", "hi"), _ci(boot)))}


def pod_split(world: World, ctrl: str, rng) -> dict:
    to_b = rng_for(world.rep, 61).random(world.rel.size) < 0.5
    ra = simulate(world, "asap", share=0.5, mask=~to_b)
    rb = simulate(world, ctrl, share=0.5, mask=to_b)
    ca, ua, cb, ub = daily(ra, "carbon"), useful_daily(ra), daily(rb, "carbon"), useful_daily(rb)
    est = (cb.sum() / ub.sum()) / (ca.sum() / ua.sum()) - 1
    idx = _mbb_index(rng, DAYS, 4, N_BOOT)
    boot = (cb[idx].sum(1) / ub[idx].sum(1)) / (ca[idx].sum(1) / ua[idx].sum(1)) - 1
    return {"estimate": est, **dict(zip(("lo", "hi"), _ci(boot)))}


def verify_all(world: World, ctrl: str) -> dict[str, dict]:
    """Every design's estimate and interval for one world."""
    rng = rng_for(world.rep, 60, sum(map(ord, world.scen.name)))
    out = {}
    out["before_after"], run = before_after(world, ctrl, rng)
    out["baseline"] = baseline(world, run, rng)
    out["switch_1d"] = switchback(world, ctrl, 1, 0, rng)
    out["switch_2d"] = switchback(world, ctrl, 2, 1, rng)
    out["switch_4d"] = switchback(world, ctrl, 4, 2, rng)
    out["pod_split"] = pod_split(world, ctrl, rng)
    return out
