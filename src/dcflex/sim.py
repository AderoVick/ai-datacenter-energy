"""Run a controller (or a schedule of controllers) through a world, hour by hour.

Each hour: new jobs join the backlog; the controller in charge returns accelerators per power level;
the dispatcher serves inference first (it is never deferred), then runs every job that would
otherwise miss its deadline at full power (a guard common to all controllers), then hands the
planned accelerators to the remaining jobs in order of least slack, the most urgent at the highest
power. If the facility would exceed its grid connection, the jobs with the most slack are throttled.
Energy, cost and emissions are then booked at the hour's true temperature, price and marginal
carbon intensity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .controllers import CONTROLLERS, Obs
from .world import END, K, LEVELS, N_GPU, P_CAP, P_GPU, P_IDLE, P_NODE, PRE, START, World, overhead, throughput

GUARD = 1.0                   # hours of slack below which a job runs at full power regardless


@dataclass
class Run:
    hours: np.ndarray             # PRE ... END-1
    carbon: np.ndarray            # kg
    cost: np.ndarray              # $
    energy: np.ndarray            # facility kWh
    it: np.ndarray                # IT kWh
    work: np.ndarray              # training work done (GPU-hours at full power)
    infer: np.ndarray             # inference served (accelerator-hours)
    gpus: np.ndarray              # (hours, K) training accelerators at each power level
    curtail: np.ndarray           # accelerator-hours throttled at the grid connection limit
    controller: np.ndarray        # name of the controller in charge
    job_id: np.ndarray            # jobs handled, their deadline and finishing hour (nan: unfinished)
    job_dl: np.ndarray
    job_done: np.ndarray

    def window(self, lo: int = START, hi: int = END) -> slice:
        return slice(lo - PRE, hi - PRE)


def dispatch(n: np.ndarray, rem, dl, par, t: int, free: float, alpha: float):
    """Accelerators and power level for every backlog job this hour."""
    f = throughput(alpha)
    m = rem.size
    gpus, level = np.zeros(m), np.full(m, K - 1)
    if m == 0:
        return gpus, level
    lax = (dl - t) - rem / par
    order = np.argsort(lax, kind="stable")
    left = max(free, 0.0)
    guarded = 0.0
    for j in order:
        if lax[j] >= GUARD or left <= 1e-9:
            break
        gpus[j] = min(par[j], rem[j], left)
        left -= gpus[j]
        guarded += gpus[j]
    plan = np.maximum(np.asarray(n, dtype=float), 0.0).copy()
    for k in range(K - 1, -1, -1):          # the guard's accelerators count against the plan
        take = min(plan[k], guarded)
        plan[k] -= take
        guarded -= take
    k = K - 1
    for j in order:
        if gpus[j] > 0:
            continue
        while k >= 0 and plan[k] <= 1e-9:
            k -= 1
        if k < 0 or left <= 1e-9:
            break
        g = min(par[j], rem[j] / f[k], left, plan[k])
        gpus[j], level[j] = g, k
        plan[k] -= g
        left -= g
    return gpus, level


def simulate(world: World, policy: str = "asap", schedule: Callable[[int], str] | None = None,
             share: float = 1.0, mask: np.ndarray | None = None) -> Run:
    w = world
    f = throughput(w.scen.alpha)
    n_gpu, pcap = N_GPU * share, P_CAP * share
    T = END - PRE
    out = {k: np.zeros(T) for k in ("carbon", "cost", "energy", "it", "work", "infer", "curtail")}
    gpus_k = np.zeros((T, K))
    names = np.empty(T, dtype=object)
    ids = np.zeros(0, dtype=int)
    rem = np.zeros(0)
    dl = np.zeros(0)
    par = np.zeros(0)
    done_at = {}
    seen = []
    for i, t in enumerate(range(PRE, END)):
        new = np.arange(*w.released(t, t + 1).indices(len(w.rel)))
        if mask is not None:
            new = new[mask[new]]
        if new.size:
            ids = np.concatenate([ids, new])
            rem = np.concatenate([rem, w.work[new]])
            dl = np.concatenate([dl, w.dl[new].astype(float)])
            par = np.concatenate([par, w.par[new]])
            seen.append(new)
        name = "asap" if t < START else (schedule(t) if schedule is not None else policy)
        names[i] = name
        n = CONTROLLERS[name](Obs(t, w, share, rem, dl, par, mask))
        inf = min(w.infer[t] * share, n_gpu)
        g, lev = dispatch(n, rem, dl, par, t, n_gpu - inf, w.scen.alpha)
        over = 1.0 + overhead(w.temp[t])
        busy_kw = LEVELS[lev] * P_GPU + P_NODE
        it_kw = inf * (P_GPU + P_NODE) + (g * busy_kw).sum() + (n_gpu - inf - g.sum()) * P_IDLE
        excess = it_kw * over - pcap
        if excess > 1e-9:                    # throttle the jobs with the most slack
            lax = (dl - t) - rem / par
            for j in np.argsort(-lax, kind="stable"):
                if excess <= 1e-9:
                    break
                per = over * (busy_kw[j] - P_IDLE)
                cut = min(g[j], excess / per)
                g[j] -= cut
                excess -= cut * per
                out["curtail"][i] += cut
            it_kw = inf * (P_GPU + P_NODE) + (g * busy_kw).sum() + (n_gpu - inf - g.sum()) * P_IDLE
        work = g * f[lev]
        rem = rem - work
        for k in range(K):
            gpus_k[i, k] = g[lev == k].sum()
        out["it"][i] = it_kw
        out["energy"][i] = it_kw * over
        out["carbon"][i] = out["energy"][i] * w.carbon[t]
        out["cost"][i] = out["energy"][i] * w.price[t] / 1000.0
        out["work"][i] = work.sum()
        out["infer"][i] = inf
        fin = rem <= 1e-6
        if fin.any():
            for j in ids[fin]:
                done_at[int(j)] = t + 1
            ids, rem, dl, par = ids[~fin], rem[~fin], dl[~fin], par[~fin]
    all_ids = np.concatenate(seen) if seen else np.zeros(0, dtype=int)
    done = np.array([done_at.get(int(j), np.nan) for j in all_ids], dtype=float)
    return Run(np.arange(PRE, END), out["carbon"], out["cost"], out["energy"], out["it"], out["work"],
               out["infer"], gpus_k, out["curtail"], names, all_ids, w.dl[all_ids], done)


def metrics(run: Run, alpha: float, lo: int = START, hi: int = END) -> dict:
    """Totals and rates over the hours [lo, hi)."""
    sl = run.window(lo, hi)
    useful = run.work[sl].sum() + run.infer[sl].sum()
    f = throughput(alpha)
    gk = run.gpus[sl]
    due = (run.job_dl >= lo) & (run.job_dl < hi)
    finish = np.where(np.isnan(run.job_done), np.inf, run.job_done)
    late = finish[due] > run.job_dl[due]
    lateness = np.minimum(finish[due], hi) - run.job_dl[due]
    return {
        "carbon_t": run.carbon[sl].sum() / 1000.0,
        "cost": run.cost[sl].sum(),
        "energy_mwh": run.energy[sl].sum() / 1000.0,
        "it_mwh": run.it[sl].sum() / 1000.0,
        "work": run.work[sl].sum(),
        "useful": useful,
        "intensity": run.carbon[sl].sum() / useful,          # kg CO2 per accelerator-hour of useful work
        "cost_unit": run.cost[sl].sum() / useful * 1000.0,   # $ per 1000 accelerator-hours
        "energy_unit": run.energy[sl].sum() / useful,         # kWh per accelerator-hour
        "pue": run.energy[sl].sum() / run.it[sl].sum(),
        "peak_kw": run.energy[sl].max(),
        "late_share": float(late.mean()) if due.any() else 0.0,
        "late_hours": float(lateness[late].mean()) if late.any() else 0.0,
        "jobs_due": int(due.sum()),
        "curtail": run.curtail[sl].sum(),
        "train_gpus": gk.sum(1).mean(),
        "capped_share": float((gk[:, :-1] * f[:-1]).sum() / max((gk * f).sum(), 1e-9)),
    }
