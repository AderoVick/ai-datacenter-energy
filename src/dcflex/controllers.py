"""Controllers: at the start of every hour, decide how many accelerators run training work, at which
power cap.

A controller sees an :class:`Obs` (the backlog of training jobs and the world's published forecasts
and history) and returns ``n``: the number of accelerators to run at each power level in the current
hour. The dispatcher in :mod:`dcflex.sim` turns that into an allocation to jobs.

* ``asap``      the status quo: every job runs as soon as it arrives, at full power.
* ``cap``       the same, at a fixed power cap of 70%.
* ``threshold`` carbon-aware rule of thumb: run freely in hours whose forecast carbon intensity is in
                the cleanest 40% of the coming day; otherwise run only jobs with less than 6 hours of
                slack.
* ``mpc``       model predictive control: a linear programme over the next 96 hours, re-solved every
                hour, with the published point forecasts and only the jobs already submitted.
* ``smpc``      the proposed controller: a two-stage stochastic programme over 12 scenarios of the
                next 96 hours, each built from a past forecast-error path and a past day's job
                submissions; this hour's decision is shared by all scenarios, later hours adapt.
* ``oracle``    the same linear programme with perfect knowledge of the next 96 hours (a bound).

The linear programme chooses accelerator-hours at each power level in each period to minimise the
cost of electricity plus a carbon price on the marginal emissions it causes, subject to the
accelerators free of inference, the facility's grid connection, and every job's deadline: by each
period's end, the work that must already be done for every job still to finish on time at its
maximum parallelism.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .world import (HORIZON, K, N_GPU, P_CAP, P_GPU, P_IDLE, P_NODE, World, marginal_kw, overhead,
                    rng_for, stack, throughput)

CARBON_PRICE = 100.0          # $/tCO2 used in the controllers' objective
N_SCEN = 12
PERIODS = np.array([1] * 12 + [2] * 6 + [4] * 18)  # hourly for 12 hours, then 2-hour and 4-hour blocks: 96 hours
STARTS = np.concatenate([[0], np.cumsum(PERIODS)[:-1]])
ENDS = STARTS + PERIODS
PEN_SHORT = 5.0               # $ per GPU-hour of overdue work per hour
PEN_OVER = 5.0                # $ per kWh above the grid connection limit
CAP_LEVEL = 1                 # the 70% cap
THRESH_Q, THRESH_LAX = 0.40, 6.0


@dataclass
class Obs:
    t: int
    world: World
    share: float                  # 1 for the whole cluster, 0.5 for one of two pods
    rem: np.ndarray               # backlog: remaining work, deadline hour, parallelism
    dl: np.ndarray
    par: np.ndarray
    mask: np.ndarray | None       # which of the world's jobs this system receives (None: all)

    @property
    def n_gpu(self) -> float:
        return N_GPU * self.share

    @property
    def pcap(self) -> float:
        return P_CAP * self.share

    def laxity(self) -> np.ndarray:
        """Hours a job can still wait if it then runs at full power and full parallelism."""
        return (self.dl - self.t) - self.rem / self.par


def _full(total, level=K - 1):
    n = np.zeros(K)
    n[level] = max(total, 0.0)
    return n


def plan_asap(obs: Obs) -> np.ndarray:
    fc = obs.world.forecast(obs.t, 1)
    return _full(min(obs.n_gpu - fc["infer"][0] * obs.share, obs.par.sum()))


def plan_cap(obs: Obs) -> np.ndarray:
    fc = obs.world.forecast(obs.t, 1)
    return _full(min(obs.n_gpu - fc["infer"][0] * obs.share, obs.par.sum()), CAP_LEVEL)


def plan_threshold(obs: Obs) -> np.ndarray:
    fc = obs.world.forecast(obs.t, 24)
    free = obs.n_gpu - fc["infer"][0] * obs.share
    if fc["carbon"][0] <= np.quantile(fc["carbon"], THRESH_Q):
        return _full(min(free, obs.par.sum()))
    urgent = obs.laxity() < THRESH_LAX
    return _full(min(free, obs.par[urgent].sum()))


# --- the linear programme ------------------------------------------------------------------------

@dataclass
class Scen:
    """One scenario of the next HORIZON hours, as the linear programme needs it."""
    cost: np.ndarray              # $/MWh including the carbon price, by hour
    over: np.ndarray              # cooling overhead, by hour
    infer: np.ndarray             # accelerators taken by inference, by hour
    rem: np.ndarray               # jobs: backlog and (sampled or known) future submissions
    dlo: np.ndarray               # deadline, hours from now
    par: np.ndarray
    relo: np.ndarray              # release, hours from now (0 for the backlog)


def _scen(price, carbon, temp, infer, jobs, carbon_price=CARBON_PRICE) -> Scen:
    return Scen(price + carbon_price * carbon, overhead(temp), infer, *jobs)


def solve_lp(scens: list[Scen], n_gpu: float, pcap: float, alpha: float):
    """Solve the (stochastic) planning problem. Returns accelerators per power level for this hour,
    or None if the solver fails."""
    f, e = throughput(alpha), marginal_kw()
    best = (e / f).min()
    S, P = len(scens), len(PERIODS)
    B = (P - 1) * K + 3 * P
    nvar = K + S * B
    c = np.zeros(nvar)
    ub = np.full(nvar, np.inf)
    b_eq = np.zeros(S * P)
    b_ub = np.zeros(S * 3 * P)
    er, ec, ev, ur, uc, uv = [], [], [], [], [], []
    for s, sc in enumerate(scens):
        o = K + s * B
        co = sc.cost * (1.0 + sc.over)
        kc = np.add.reduceat(co, STARTS) / 1000.0
        cap = np.maximum(n_gpu - np.maximum.reduceat(sc.infer, STARTS), 0.0)
        base = sc.infer * (P_GPU + P_NODE) + (n_gpu - sc.infer) * P_IDLE
        powlim = np.minimum.reduceat(pcap / (1.0 + sc.over) - base, STARTS)
        dlo, rem, par, relo = sc.dlo[None, :], sc.rem[None, :], sc.par[None, :], sc.relo[None, :]
        must = np.clip(rem - par * np.clip(dlo - ENDS[:, None], 0, None), 0, None).sum(1)
        avail = ((relo < ENDS[:, None]) * rem).sum(1)
        par_ok = ((relo <= STARTS[:, None]) * par).sum(1)
        cap = np.minimum(cap, par_ok)
        value = best * co.mean() / 1000.0

        ni = np.empty((P, K), dtype=int)
        ni[0] = np.arange(K)
        ni[1:] = o + np.arange((P - 1) * K).reshape(P - 1, K)
        wi = o + (P - 1) * K + np.arange(P)
        si, oi = wi + P, wi + 2 * P
        np.add.at(c, ni.ravel(), (np.outer(kc, e) / S).ravel())
        c[wi[-1]] -= value / S
        c[si] += PEN_SHORT * PERIODS / S
        c[oi] += PEN_OVER * PERIODS / S
        ub[wi] = avail
        rows = s * P + np.arange(P)
        er += [rows, rows[1:], np.repeat(rows, K)]
        ec += [wi, wi[:-1], ni.ravel()]
        ev += [np.ones(P), -np.ones(P - 1), -(PERIODS[:, None] * f[None, :]).ravel()]
        q = s * 3 * P + np.arange(P)
        ur += [np.repeat(q, K), np.repeat(q + P, K), q + P, q + 2 * P, q + 2 * P]
        uc += [ni.ravel(), ni.ravel(), oi, wi, si]
        uv += [np.ones(P * K), np.tile(e, P), -np.ones(P), -np.ones(P), -np.ones(P)]
        b_ub[q], b_ub[q + P], b_ub[q + 2 * P] = cap, powlim, -must
    a_eq = coo_matrix((np.concatenate(ev), (np.concatenate(er), np.concatenate(ec))), shape=(S * P, nvar))
    a_ub = coo_matrix((np.concatenate(uv), (np.concatenate(ur), np.concatenate(uc))), shape=(S * 3 * P, nvar))
    res = linprog(c, A_ub=a_ub.tocsr(), b_ub=b_ub, A_eq=a_eq.tocsr(), b_eq=b_eq,
                  bounds=np.column_stack([np.zeros(nvar), ub]), method="highs")
    if res.status != 0:
        return None
    return np.maximum(res.x[:K], 0.0)


def _backlog(obs: Obs):
    return (obs.rem, (obs.dl - obs.t).astype(float), obs.par, np.zeros_like(obs.rem))


def _jobs(obs: Obs, idx: np.ndarray, shift: int, t_ref: int):
    """Jobs of the world with indices idx, released `shift` hours later than they really were,
    as (rem, deadline offset, parallelism, release offset) relative to hour t_ref."""
    w = obs.world
    if obs.mask is not None:
        idx = idx[obs.mask[idx]]
    rel = w.rel[idx] + shift
    return (w.work[idx], (w.dl[idx] + shift - t_ref).astype(float), w.par[idx], (rel - t_ref).astype(float))


def _cat(*parts):
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def plan_lp(obs: Obs, mode: str, carbon_price: float = CARBON_PRICE) -> np.ndarray:
    w, t, sh, H = obs.world, obs.t, obs.share, HORIZON
    if mode == "oracle":
        tr = w.truth(t)
        fut = _jobs(obs, np.arange(*w.released(t + 1, t + H).indices(len(w.rel))), 0, t)
        scens = [_scen(tr["price"], tr["carbon"], tr["temp"], tr["infer"] * sh, _cat(_backlog(obs), fut),
                       carbon_price)]
    elif mode == "mpc":
        fc = w.forecast(t)
        scens = [_scen(fc["price"], fc["carbon"], fc["temp"], fc["infer"] * sh, _backlog(obs), carbon_price)]
    else:
        fc = w.forecast(t)
        g = rng_for(w.rep, 50, t, int(sh * 100))
        past = g.integers(t - 168 - H + 1, t - H + 1, size=N_SCEN)
        back = g.integers(1, 5, size=N_SCEN)
        lead = np.arange(1, H)
        scens = []
        for s in range(N_SCEN):
            r = fc["residual"] - w.err_r[past[s]]
            price, carbon = stack(r, w.scen.grid, w.fuel[t])
            temp = fc["temp"] - w.err_t[past[s]]
            inf = fc["infer"] / (1.0 + w.err_i[past[s]]) * sh
            # a past stretch of submissions, aligned by hour of day and never later than now
            src = t + lead - 24 * (back[s] + lead // 24)
            lo, hi = w.first[src], w.first[src + 1]
            idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if hi.sum() > lo.sum() else \
                np.zeros(0, dtype=int)
            shift = np.repeat(t + lead - src, hi - lo)
            if obs.mask is not None:
                keep = obs.mask[idx]
                idx, shift = idx[keep], shift[keep]
            fut = (w.work[idx], (w.dl[idx] + shift - t).astype(float), w.par[idx],
                   (w.rel[idx] + shift - t).astype(float))
            scens.append(_scen(price, carbon, temp, inf, _cat(_backlog(obs), fut), carbon_price))
    n = solve_lp(scens, obs.n_gpu, obs.pcap, w.scen.alpha)
    return plan_asap(obs) if n is None else n


CONTROLLERS = {
    "asap": plan_asap,
    "cap": plan_cap,
    "threshold": plan_threshold,
    "mpc": lambda o: plan_lp(o, "mpc"),
    "smpc": lambda o: plan_lp(o, "smpc"),
    "oracle": lambda o: plan_lp(o, "oracle"),
}
