"""A simulated AI data centre and the regional grid it draws power from.

One replicate is a *world*: hourly outdoor temperature; a grid whose demand, solar and wind output
pass through a merit order that sets the hourly price and the marginal carbon intensity; the
cluster's inference demand; a stream of flexible training jobs; and the forecasts that a controller
would have seen at every hour. Everything is drawn from counter-based random streams keyed by
(seed, replicate, stream), so scenarios that differ in one setting share every other draw.

Units: power in kW, energy in kWh, prices in $/MWh, carbon intensity in tCO2/MWh (= kg/kWh), work
in GPU-hours at full power. The grid is expressed in shares of its typical peak demand.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# --- the facility --------------------------------------------------------------------------------
N_GPU = 1000                      # accelerators in the cluster
P_GPU, P_NODE, P_IDLE = 0.70, 0.25, 0.10   # kW: accelerator at full power, rest of its node, idle draw
LEVELS = np.array([0.60, 0.70, 0.85, 1.00])  # power caps, as a share of full accelerator power
K = len(LEVELS)
P_CAP = 1150.0                    # kW, the facility's grid connection limit
INFER_SHARE = 0.30                # mean share of accelerators serving inference

# --- the timeline (hours) ------------------------------------------------------------------------
PRE = 264                         # forecast and arrival history before the simulation starts
WARMUP = 72                       # status-quo operation before the evaluation window
WINDOW = 672                      # 28 days evaluated
HORIZON = 96                      # planning horizon of the model-based controllers
START = PRE + WARMUP              # first hour of the evaluation window
END = START + WINDOW
T_TOTAL = END + HORIZON + 2

SEED = 20261225

# --- the grid: merit orders (width as a share of peak demand, price low, price high, tCO2/MWh) ----
GRIDS = {
    # clean baseload, then combined-cycle gas, then peaking plant: cheap hours are also clean hours
    "gas": [(0.42, 2.0, 6.0, 0.00), (0.42, 45.0, 70.0, 0.40), (0.30, 120.0, 220.0, 0.70)],
    # a coal block between the clean baseload and gas: at night and on weak-renewable middays the
    # marginal plant is cheap coal, in the evening dearer but cleaner gas, so cost and carbon disagree
    "coal": [(0.36, 2.0, 6.0, 0.00), (0.26, 25.0, 35.0, 0.98), (0.30, 50.0, 72.0, 0.40),
             (0.25, 120.0, 220.0, 0.70)],
}
SCARCITY_PRICE, SCARCITY_CARBON = 400.0, 0.75
BLEND = 0.02                      # width of the transition between marginal plants (share of peak)
SOLAR_CAP, WIND_CAP = 0.45, 0.30  # installed capacity, shares of peak demand


@dataclass(frozen=True)
class Scenario:
    name: str
    grid: str = "gas"
    util: float = 0.68            # mean demand for accelerators (inference + training), share of N_GPU
    slack_scale: float = 1.0      # multiplies every job's deadline slack
    alpha: float = 0.45           # throughput under a power cap u is u ** alpha
    label: str = ""


SCENARIOS = {
    "base": Scenario("base", label="Gas grid, cluster 68% loaded"),
    "coal": Scenario("coal", grid="coal", label="Coal at the margin: cheap hours are dirty"),
    "busy": Scenario("busy", util=0.84, label="Cluster 84% loaded"),
    "tight": Scenario("tight", slack_scale=0.4, label="Deadlines 60% tighter"),
}


def rng_for(rep: int, stream: int, *extra: int) -> np.random.Generator:
    return np.random.default_rng([SEED, rep, stream, *extra])


def throughput(alpha: float) -> np.ndarray:
    """Work per accelerator-hour at each power level (1 at full power)."""
    return LEVELS ** alpha


def marginal_kw() -> np.ndarray:
    """Power drawn by a busy accelerator at each level, above what it would draw idle (kW)."""
    return LEVELS * P_GPU + P_NODE - P_IDLE


def overhead(temp) -> np.ndarray:
    """Cooling and power-distribution overhead as a share of IT power (PUE - 1), by outdoor temperature.

    Below 8 C the load is met by free cooling, above 16 C by chillers whose efficiency falls as the
    outdoor air warms; in between the two are blended."""
    temp = np.asarray(temp, dtype=float)
    cop = np.clip(7.0 - 0.18 * (temp - 18.0), 3.0, 7.5)
    free = np.clip((16.0 - temp) / 8.0, 0.0, 1.0)
    return 0.06 + (1.0 - free) / cop + free / 25.0


def stack(residual, grid: str, fuel=1.0):
    """Price ($/MWh) and marginal carbon intensity (tCO2/MWh) at a residual demand (share of peak)."""
    r = np.asarray(residual, dtype=float)
    bands = GRIDS[grid]
    edges = np.concatenate([[0.0], np.cumsum([b[0] for b in bands])])
    sig = lambda x: 1.0 / (1.0 + np.exp(-x / BLEND))  # noqa: E731
    carbon = np.zeros_like(r)
    price = np.full_like(r, SCARCITY_PRICE)
    for i, (width, lo, hi, c) in enumerate(bands):
        lower = 1.0 if i == 0 else sig(r - edges[i])
        carbon += c * (lower - sig(r - edges[i + 1]))
        inside = (r >= (edges[i] if i else -np.inf)) & (r < edges[i + 1])
        pos = np.clip((r - edges[i]) / width, 0.0, 1.0)
        p = lo + (hi - lo) * pos
        price = np.where(inside, p * (fuel if c > 0 else 1.0), price)
    carbon += SCARCITY_CARBON * sig(r - edges[-1])
    price = np.where(r < 0, 0.0, price)              # curtailment: surplus renewables
    return price, carbon


def _ar1(rng, n, phi, sd=1.0):
    z = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = z[0] * sd
    s = sd * np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + s * z[i]
    return x


def _bump(h, centre, width):
    return np.exp(-0.5 * ((h - centre) / width) ** 2)


def forecast_errors(rng, n: int, H: int, smax: float, tau: float, phi: float = 0.85) -> np.ndarray:
    """Errors (forecast minus truth) of forecasts issued at each hour for the next H hours.

    The error of the forecast issued at t for t+l is the sum of the revisions made at t+1 ... t+l+1,
    so forecasts of the same hour from successive issues move like a random walk towards the truth.
    Each revision is smooth across lead times and independent across issue times. The error sd at
    lead l is smax * (1 - exp(-(l + 1) / tau))."""
    sig = smax * (1.0 - np.exp(-np.arange(1, H + 1) / tau))
    v = np.diff(np.concatenate([[0.0], sig ** 2]))
    z = rng.standard_normal((n + H + 1, H))
    for m in range(1, H):
        z[:, m] = phi * z[:, m - 1] + np.sqrt(1 - phi ** 2) * z[:, m]
    rev = z * np.sqrt(v)[None, :]
    err = np.zeros((n, H))
    for i in range(H):
        err[:, i:] += rev[i + 1: i + 1 + n, : H - i]
    return err


@dataclass
class World:
    scen: Scenario
    rep: int
    temp: np.ndarray              # outdoor temperature, C
    demand: np.ndarray            # grid demand, share of peak
    solar: np.ndarray
    wind: np.ndarray
    residual: np.ndarray          # demand - solar - wind
    fuel: np.ndarray              # fossil fuel price factor (not forecastable)
    price: np.ndarray             # $/MWh
    carbon: np.ndarray            # marginal tCO2/MWh
    infer: np.ndarray             # accelerators needed for inference
    err_r: np.ndarray             # forecast errors: residual demand, temperature, inference (relative)
    err_t: np.ndarray
    err_i: np.ndarray
    rel: np.ndarray               # training jobs, sorted by release hour
    work: np.ndarray              # GPU-hours at full power
    par: np.ndarray               # accelerators the job can use at once
    dl: np.ndarray                # deadline hour (work must be done before it)
    first: np.ndarray = field(repr=False, default=None)   # first[h]: index of the first job released at h

    def forecast(self, t: int, H: int = HORIZON):
        """What a controller sees at the start of hour t for hours t ... t+H-1."""
        r = self.residual[t:t + H] + self.err_r[t, :H]
        temp = self.temp[t:t + H] + self.err_t[t, :H]
        inf = self.infer[t:t + H] * (1.0 + self.err_i[t, :H])
        price, carbon = stack(r, self.scen.grid, self.fuel[t])
        return {"residual": r, "temp": temp, "infer": inf, "price": price, "carbon": carbon}

    def truth(self, t: int, H: int = HORIZON):
        sl = slice(t, t + H)
        return {"residual": self.residual[sl], "temp": self.temp[sl], "infer": self.infer[sl],
                "price": self.price[sl], "carbon": self.carbon[sl]}

    def released(self, h0: int, h1: int) -> slice:
        """Jobs released in hours [h0, h1)."""
        return slice(self.first[max(h0, 0)], self.first[min(h1, T_TOTAL)])


def make_world(scen: Scenario, rep: int) -> World:
    n = T_TOTAL
    t = np.arange(n)
    hour = t % 24
    day = t // 24
    weekend = (day % 7) >= 5

    # weather: climate drawn per replicate, a slow seasonal drift, a daily cycle and weather systems
    g = rng_for(rep, 1)
    t_mean, amp, drift = g.uniform(12, 26), g.uniform(4, 7), g.uniform(-0.15, 0.15)
    temp = (t_mean + drift * (t - START) / 24.0 + amp * np.cos(2 * np.pi * (hour - 15) / 24)
            + _ar1(g, n, 0.985, 3.0))

    # grid demand
    g = rng_for(rep, 2)
    prof = 0.64 + 0.10 * _bump(hour, 9, 2.5) + 0.12 * _bump(hour, 14, 4) + 0.22 * _bump(hour, 19.5, 2.2)
    demand = (prof * np.where(weekend, 0.92, 1.0)
              * (1 + 0.012 * np.maximum(temp - 22, 0) + 0.008 * np.maximum(12 - temp, 0))
              * np.exp(_ar1(g, n, 0.95, 0.02)))
    # solar: a clear-sky curve dimmed by clouds; wind: a persistent capacity factor
    g = rng_for(rep, 3)
    clear = np.clip(np.sin(np.pi * (hour - 6) / 13), 0, None) ** 1.3
    cloud = 1 / (1 + np.exp(-(_ar1(g, n, 0.97, 1.6) - 0.6)))
    solar = SOLAR_CAP * clear * (1 - 0.8 * cloud)
    g = rng_for(rep, 4)
    wind = WIND_CAP / (1 + np.exp(-(_ar1(g, n, 0.985, 1.3) - 0.8)))
    # what the merit order actually sees also moves with outages, imports and ramping limits, which
    # no published forecast anticipates
    g = rng_for(rep, 5)
    surprise = _ar1(g, n + HORIZON, 0.7, 0.03)
    residual = demand - solar - wind + surprise[:n]
    fuel = np.exp(_ar1(g, n, 0.998, 0.08))
    price, carbon = stack(residual, scen.grid, fuel)

    # inference demand: a daily cycle, weekly dip, slow growth and noise
    g = rng_for(rep, 6)
    prof_i = 0.72 + 0.45 * _bump(hour, 16, 4.5)
    prof_i = prof_i / prof_i.mean()
    infer = (N_GPU * INFER_SHARE * prof_i * np.where(weekend, 0.9, 1.0) * (1 + 0.0015 * (day - START // 24))
             * np.exp(_ar1(g, n, 0.9, 0.07)))
    infer = np.clip(infer, 0, 0.6 * N_GPU)

    # forecasts
    err_r = forecast_errors(rng_for(rep, 7), n, HORIZON, 0.07, 16.0)
    err_r -= np.lib.stride_tricks.sliding_window_view(surprise, HORIZON)[:n]   # forecasts miss the surprise
    err_t = forecast_errors(rng_for(rep, 8), n, HORIZON, 2.5, 30.0)
    err_i = forecast_errors(rng_for(rep, 9), n, HORIZON, 0.10, 8.0)

    # training jobs: more submitted in working hours; sizes heavy-tailed; deadlines with slack
    g = rng_for(rep, 10)
    mean_work = _mean_lognormal(40.0, 1.1, 1500.0)
    lam0 = (scen.util - INFER_SHARE) * N_GPU / mean_work
    prof_j = 1.0 + 1.0 * ((hour >= 8) & (hour < 19) & ~weekend)
    lam = lam0 * prof_j / prof_j.mean()
    counts = g.poisson(lam)
    rel = np.repeat(t, counts)
    m = rel.size
    work = np.minimum(np.exp(np.log(40.0) + 1.1 * g.standard_normal(m)), 1500.0)
    par = g.choice([8, 16, 32, 64], size=m, p=[0.35, 0.30, 0.20, 0.15]).astype(float)
    slack = g.choice([3, 12, 24, 48, 72], size=m, p=[0.15, 0.20, 0.30, 0.20, 0.15]) * scen.slack_scale
    dl = rel + np.ceil(work / par) + np.round(slack)
    first = np.searchsorted(rel, np.arange(n + 1))
    return World(scen, rep, temp, demand, solar, wind, residual, fuel, price, carbon, infer, err_r, err_t,
                 err_i, rel.astype(int), work, par, dl.astype(int), first)


def _mean_lognormal(median, sigma, cap, n=200_000):
    z = np.random.default_rng(0).standard_normal(n)
    return float(np.minimum(median * np.exp(sigma * z), cap).mean())
